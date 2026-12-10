"""Explicit mesh-to-stage2 coordinate conversion and cache fingerprinting.

The shape VAE consumes a topology-bearing mesh in TRELLIS' canonical cube;
using the already sampled ``full_local`` point cloud would not reproduce the
official O-Voxel target.  This module therefore applies the same transform
chain as ``multi_view_trellisv2_stage1.dataset`` to every mesh vertex, preserves faces, and
clips triangles against the local cube before O-Voxel conversion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from multi_view_trellisv2_common.geometry_contract import (
    CLEAN_GT_GEOMETRY_SOURCES,
    GEOMETRY_REBASE_CONTRACT,
    geometry_view_index,
)

from multi_view_trellisv2_stage1.geometry import (
    Y_UP_TO_Z_UP,
    load_mesh_arrays,
    transform_points,
    world_points_to_da3_first,
)


# Reference extent for callers using official standalone object normalization.
# Stage2 training retains Stage1's DTT-centred unit cube instead.
TRELLIS_OBJECT_SPACE_EXTENT = 0.99999


class EmptyGeometryError(ValueError):
    """A valid geometry operation produced no usable triangles or voxels."""


@dataclass(frozen=True)
class ObjectSpaceFrame:
    """Stage2 similarity frame in the DA3-first gauge.

    ``normalization_scale`` is a multiplicative factor.  Thus
    ``(points_da3 - center_da3) * normalization_scale`` maps points to the
    prepared local reconstruction cube. The optional metadata fields
    are retained for audit output and do not participate in the transform.
    """

    center_da3: np.ndarray
    normalization_scale: float
    bounds_da3: np.ndarray
    center_world: np.ndarray
    center_source: str


# Version 8 retains Stage1's DTT centre and partial scale without an AABB reframe.
# Keep this in lockstep with SHAPE_CACHE_CONTRACT_VERSION in shape_cache.py.
SHAPE_CACHE_KEY_VERSION = 8


def _mesh_path(record: Mapping[str, Any], scene_root: str | Path | None) -> Path:
    model = record.get("model", record)
    value = model.get("path") or model.get("uri") if isinstance(model, Mapping) else model
    if not value:
        raise ValueError("object record has no mesh path")
    path = Path(str(value)).expanduser()
    if not path.is_absolute() and scene_root is not None:
        path = Path(scene_root).expanduser() / path
    if not path.is_file():
        raise FileNotFoundError(f"object mesh does not exist: {path}")
    return path


def _needs_axis_conversion(
    record: Mapping[str, Any], *, subset: str, coordinate_system: str
) -> bool:
    if record.get("world_from_canonical_model_dataset_z_up") is not None:
        return False
    note = str(record.get("pose_note") or "").lower()
    system = str(coordinate_system or record.get("coordinate_system") or "").lower()
    if "composed_glb_right_handed_y_up" in system:
        return True
    if str(subset).lower() in {"gen", "real2sim"}:
        return True
    return "y_up" in note or "y-up" in note or "composed" in note


def _visible_views(sample: Any, obj: Any) -> list[bool] | None:
    dtt_metadata = getattr(sample.dtt_sample, "metadata", {}) or {}
    selected_masks = dtt_metadata.get("selected_masks")
    if selected_masks is None:
        return None
    return [
        bool(np.any(np.asarray(mask) == int(obj.mask_id)))
        for mask in np.asarray(selected_masks)
    ]


def _world_to_da3_first(sample: Any, obj: Any, vertices_world: np.ndarray) -> np.ndarray:
    """Apply the multi_view_trellisv2_stage1 world/DA3 camera contract to mesh vertices."""

    dtt_metadata = getattr(sample.dtt_sample, "metadata", {}) or {}
    if dtt_metadata.get("geometry_source") in CLEAN_GT_GEOMETRY_SOURCES:
        if not np.isclose(float(obj.rho_s), 1.0):
            raise ValueError("clean GT frame must retain unit scale")
        # multi_view_trellisv2_stage1 targets stay clean; noisy observation cameras must never
        # enter mesh rasterization (nor later stage2 geometry consumers).
        return np.asarray(transform_points(vertices_world, sample.first_from_world), dtype=np.float64)
    vertices_da3 = world_points_to_da3_first(
        vertices_world,
        sample.first_from_world,
        float(obj.rho_s),
        scene_units=1.0,
        gt_camera_from_first=sample.metadata.get("gt_camera_from_first"),
        gt_intrinsics=sample.metadata.get("gt_intrinsics"),
        da3_camera_from_first=dtt_metadata.get("da3_camera_from_first"),
        da3_intrinsics=dtt_metadata.get("da3_intrinsics"),
        visible_views=_visible_views(sample, obj),
        view_index=geometry_view_index(dtt_metadata.get("selected_masks"), obj.mask_id),
    )
    return np.asarray(vertices_da3, dtype=np.float64)


def object_space_frame(
    sample: Any,
    obj: Any,
    *,
    vertices_world: np.ndarray | None = None,
    vertices_da3: np.ndarray | None = None,
) -> ObjectSpaceFrame:
    """Return the prepared local frame or a predicted-center fallback.

    Production Stage2 objects carry the unchanged Stage1 frame in
    ``object_center_da3``/``object_space_scale``.  The fallback is retained
    for small diagnostic callers: it uses the DTT predicted center and the
    stored inverse partial scale, never a manifest AABB center.
    """

    cached_center = getattr(obj, "object_center_da3", None)
    cached_scale = getattr(obj, "object_space_scale", None)
    if cached_center is not None and cached_scale is not None:
        cached_bounds = getattr(obj, "object_bounds_da3", None)
        bounds = (
            np.asarray(cached_bounds, dtype=np.float64)
            if cached_bounds is not None
            else np.full((2, 3), np.nan, dtype=np.float64)
        )
        return ObjectSpaceFrame(
            center_da3=np.asarray(cached_center, dtype=np.float64).reshape(3),
            normalization_scale=float(cached_scale),
            bounds_da3=bounds,
            center_world=np.asarray(
                getattr(obj, "object_center_world", np.full(3, np.nan)),
                dtype=np.float64,
            ).reshape(3),
            center_source=str(
                getattr(obj, "object_center_source", "prepared_stage2_frame")
            ),
        )

    if vertices_da3 is None:
        if vertices_world is None:
            vertices_world, _, _ = mesh_vertices_world(sample, obj)
        vertices_world = np.asarray(vertices_world, dtype=np.float64)
        vertices_da3 = _world_to_da3_first(sample, obj, vertices_world)
    vertices_da3 = np.asarray(vertices_da3, dtype=np.float64)
    finite = np.isfinite(vertices_da3).all(axis=1)
    if not bool(finite.any()):
        raise ValueError("mesh has no finite DA3 vertices for object normalization")
    bounds_da3 = np.stack(
        [vertices_da3[finite].min(axis=0), vertices_da3[finite].max(axis=0)]
    )
    max_extent = float((bounds_da3[1] - bounds_da3[0]).max())
    if not np.isfinite(max_extent) or max_extent <= 1.0e-12:
        raise ValueError(
            f"mesh has a degenerate DA3 AABB: {bounds_da3.tolist()}"
        )
    center_value = getattr(obj, "predicted_center_da3", None)
    partial_scale = getattr(obj, "partial_scale", None)
    if center_value is None or partial_scale is None:
        raise ValueError(
            "Stage2 object has no prepared frame or decoded predicted center"
        )
    center_da3 = np.asarray(center_value, dtype=np.float64).reshape(3)
    scale = float(np.asarray(partial_scale).reshape(()))
    if not np.isfinite(center_da3).all() or not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("predicted center and partial scale must be finite and valid")
    normalization_scale = 1.0 / scale
    return ObjectSpaceFrame(
        center_da3=np.asarray(center_da3, dtype=np.float64),
        normalization_scale=float(normalization_scale),
        bounds_da3=bounds_da3,
        center_world=np.full(3, np.nan, dtype=np.float64),
        center_source="dtt_predicted_center_da3",
    )


def object_space_points(
    points_da3: Any,
    frame: ObjectSpaceFrame,
    *,
    clip_bound: float | None = None,
) -> np.ndarray:
    """Map DA3-first points into the supplied object-space frame."""

    points = np.asarray(points_da3, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_da3 must have shape [N,3]")
    local = (points - frame.center_da3[None]) * float(frame.normalization_scale)
    keep = np.isfinite(local).all(axis=1)
    if clip_bound is not None:
        bound = float(clip_bound)
        if not np.isfinite(bound) or bound <= 0.0:
            raise ValueError("clip_bound must be finite and positive")
        keep &= (np.abs(local) <= bound).all(axis=1)
    return local[keep].astype(np.float32, copy=False)


def mesh_vertices_world(sample: Any, obj: Any) -> tuple[np.ndarray, np.ndarray, Path]:
    """Flatten the object mesh and apply its manifest pose exactly once."""

    record = dict(obj.record)
    path = _mesh_path(record, sample.scene.get("_dtt_root"))
    vertices, faces = load_mesh_arrays(path)
    pose = record.get("world_from_canonical_model_dataset_z_up")
    if pose is None:
        pose = record.get("world_from_model")
    coordinate_system = str(
        sample.scene.get("coordinate_system")
        or (sample.scene.get("scene", {}) or {}).get("coordinate_system")
        or ""
    )
    if pose is not None:
        matrix = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        source_subset = str(sample.scene.get("subset") or sample.subset)
        if _needs_axis_conversion(
            record, subset=source_subset, coordinate_system=coordinate_system
        ):
            matrix = np.asarray(Y_UP_TO_Z_UP, dtype=np.float64) @ matrix
        vertices = np.asarray(transform_points(vertices, matrix), dtype=np.float64)
    units = float(sample.metadata.get("scene_units_in_meters", 1.0))
    if not np.isfinite(units) or units <= 0:
        raise ValueError(f"invalid scene unit scale: {units}")
    return vertices * units, faces.astype(np.int64, copy=False), path


def mesh_vertices_local(sample: Any, obj: Any) -> tuple[np.ndarray, np.ndarray, Path]:
    """Apply world -> first camera -> DA3 gauge -> prepared object space."""

    vertices_world, faces, path = mesh_vertices_world(sample, obj)
    vertices_da3 = _world_to_da3_first(sample, obj, vertices_world)
    frame = object_space_frame(
        sample, obj, vertices_world=vertices_world, vertices_da3=vertices_da3
    )
    return (
        (vertices_da3 - frame.center_da3[None]) * frame.normalization_scale
    ).astype(np.float32, copy=False), faces, path


def _clip_polygon_axis(
    polygon: list[np.ndarray], axis: int, threshold: float, keep_greater: bool
) -> list[np.ndarray]:
    if not polygon:
        return []

    def inside(point: np.ndarray) -> bool:
        return bool(point[axis] >= threshold) if keep_greater else bool(point[axis] <= threshold)

    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = float(current[axis] - previous[axis])
            ratio = 0.0 if abs(denominator) < 1.0e-15 else (
                threshold - float(previous[axis])
            ) / denominator
            output.append(previous + np.clip(ratio, 0.0, 1.0) * (current - previous))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return output


def clip_mesh_to_cube(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    bound: float = 0.5,
    epsilon: float = 1.0e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip triangles to ``[-bound+eps, bound-eps]^3``.

    Triangle clipping, rather than vertex clamping or dropping every crossing
    face, keeps the surface closed enough for the official flexible-dual-grid
    conversion when the object frame places a small part outside the cube.
    """

    values = np.asarray(vertices, dtype=np.float64)
    indices = np.asarray(faces, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("vertices must have shape [N,3]")
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("faces must have shape [M,3]")
    low, high = -float(bound) + float(epsilon), float(bound) - float(epsilon)
    triangles = values[indices]
    overlap = np.isfinite(triangles).all(axis=(1, 2))
    overlap &= (triangles.max(axis=1) >= low).all(axis=1)
    overlap &= (triangles.min(axis=1) <= high).all(axis=1)
    triangles = triangles[overlap]
    if not len(triangles):
        raise EmptyGeometryError("mesh has no triangles inside the stage2 local cube")
    contained = ((triangles >= low) & (triangles <= high)).all(axis=(1, 2))
    if contained.all():
        # Preserve triangle order and the exact downstream filtering/rounding.
        clipped_vertices = triangles.reshape(-1, 3)
        clipped_faces = np.arange(len(clipped_vertices)).reshape(-1, 3)
    else:
        triangle_vertices: list[np.ndarray] = []
        triangle_faces: list[tuple[int, int, int]] = []
        for triangle, inside in zip(triangles, contained):
            polygon = [triangle[0], triangle[1], triangle[2]]
            if not inside:
                for axis in range(3):
                    polygon = _clip_polygon_axis(polygon, axis, low, True)
                    polygon = _clip_polygon_axis(polygon, axis, high, False)
            if len(polygon) < 3:
                continue
            start = len(triangle_vertices)
            triangle_vertices.extend(np.asarray(point, dtype=np.float64) for point in polygon)
            for offset in range(1, len(polygon) - 1):
                triangle_faces.append((start, start + offset, start + offset + 1))
        if not triangle_faces:
            raise EmptyGeometryError("mesh has no triangles inside the stage2 local cube")
        clipped_vertices = np.asarray(triangle_vertices, dtype=np.float64)
        clipped_faces = np.asarray(triangle_faces, dtype=np.int64)
    tri = clipped_vertices[clipped_faces]
    area2 = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    keep = np.isfinite(area2) & (area2 > 1.0e-12)
    clipped_faces = clipped_faces[keep]
    if not len(clipped_faces):
        raise EmptyGeometryError("mesh clipping produced only degenerate triangles")
    # Merge repeated polygon vertices to reduce O-Voxel input size.
    rounded = np.round(np.clip(clipped_vertices, low, high), decimals=8)
    # Sort numeric columns directly: np.unique(axis=0) uses structured-row
    # comparisons, which dominate clipping time on large complete meshes.
    # Keep the same lexicographic vertex order, rounding and face remapping.
    order = np.lexsort((rounded[:, 2], rounded[:, 1], rounded[:, 0]))
    sorted_vertices = rounded[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = np.any(sorted_vertices[1:] != sorted_vertices[:-1], axis=1)
    unique = sorted_vertices[first]
    inverse = np.empty(len(order), dtype=np.intp)
    inverse[order] = np.cumsum(first, dtype=np.intp) - 1
    clipped_faces = inverse[clipped_faces]
    return unique.astype(np.float32), clipped_faces.astype(np.int32)


def local_mesh_for_shape_encoder(
    sample: Any, obj: Any, *, epsilon: float = 1.0e-5
) -> tuple[np.ndarray, np.ndarray, Path]:
    vertices, faces, path = mesh_vertices_local(sample, obj)
    vertices, faces = clip_mesh_to_cube(
        vertices, faces, bound=0.5, epsilon=float(epsilon)
    )
    return vertices, faces, path


def conservative_mesh_voxel_coords(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    resolution: int,
    bound: float = 0.5,
) -> np.ndarray:
    """Conservatively rasterize clipped triangles onto the flow support grid."""

    import torch

    from .shape_cache import import_ovoxel_for_conversion

    resolution = int(resolution)
    if resolution < 1:
        raise ValueError("resolution must be positive")
    bound = float(bound)
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive")
    o_voxel = import_ovoxel_for_conversion()
    coords, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=torch.from_numpy(
            np.asarray(vertices, dtype=np.float32)
        ).contiguous(),
        faces=torch.from_numpy(np.asarray(faces, dtype=np.int32)).contiguous(),
        grid_size=resolution,
        aabb=[[-bound, -bound, -bound], [bound, bound, bound]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1.0e-2,
        timing=False,
    )
    coords = coords.detach().cpu().numpy().astype(np.int32, copy=False)
    if not len(coords):
        raise EmptyGeometryError("triangle voxelization produced no flow support")
    if np.any(coords < 0) or np.any(coords >= resolution):
        raise ValueError("triangle voxelization produced out-of-bounds support")
    return np.unique(coords, axis=0)


def shape_cache_key(sample: Any, obj: Any, *, resolution: int) -> str:
    """Hash every quantity that changes the topology-bearing local target."""

    try:
        path = _mesh_path(obj.record, sample.scene.get("_dtt_root"))
        stat = path.stat()
        mesh_identity = [str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)]
    except (OSError, ValueError):
        mesh_identity = [str(getattr(obj, "mesh_path", "")), None, None]
    object_center = getattr(obj, "object_center_da3", None)
    object_scale = getattr(obj, "object_space_scale", None)
    object_bounds = getattr(obj, "object_bounds_da3", None)
    if object_center is None or object_scale is None:
        # Compatibility for diagnostic callers that construct a bare object;
        # production Stage2Dataset always populates the Stage1 local frame.
        object_center = getattr(obj, "predicted_center_da3")
        object_scale = 1.0 / max(float(getattr(obj, "partial_scale")), 1.0e-8)
    payload = {
        "version": SHAPE_CACHE_KEY_VERSION,
        "geometry_rebase": sample.metadata.get("geometry_rebase", GEOMETRY_REBASE_CONTRACT),
        "geometry_view_position": geometry_view_index(
            getattr(getattr(sample, "dtt_sample", None), "metadata", {}).get("selected_masks"), obj.mask_id),
        "gt_camera_from_first": sample.metadata.get("gt_camera_from_first"),
        "gt_intrinsics": sample.metadata.get("gt_intrinsics"),
        "da3_camera_from_first": getattr(getattr(sample, "dtt_sample", None), "metadata", {}).get("da3_camera_from_first"),
        "da3_intrinsics": getattr(getattr(sample, "dtt_sample", None), "metadata", {}).get("da3_intrinsics"),
        "scene_id": str(sample.scene_id),
        "subset": str(sample.subset),
        "object_id": str(obj.object_id),
        "mask_id": int(obj.mask_id),
        "selected_view_indices": [int(value) for value in sample.view_indices],
        "object_center_da3": np.asarray(object_center).tolist(),
        "object_space_scale": float(object_scale),
        "object_bounds_da3": None if object_bounds is None else np.asarray(object_bounds).round(8).tolist(),
        "dtt_predicted_center_da3": None
        if getattr(obj, "dtt_predicted_center_da3", None) is None
        else np.asarray(obj.dtt_predicted_center_da3).round(8).tolist(),
        "stage1_center_da3": None
        if getattr(obj, "stage1_center_da3", None) is None
        else np.asarray(obj.stage1_center_da3).round(8).tolist(),
        "rho_s": round(float(obj.rho_s), 10),
        "first_from_world": np.asarray(sample.first_from_world).round(10).tolist(),
        "record": obj.record,
        "mesh": mesh_identity,
        "resolution": int(resolution),
        "coarse_frame": None if getattr(obj, "coarse_frame", None) is None else obj.coarse_frame.to_dict(),
        "mesh_clip_epsilon": sample.metadata.get("stage2_mesh_clip_epsilon"),
    }
    for name in ("gt_camera_from_first", "gt_intrinsics", "da3_camera_from_first", "da3_intrinsics"):
        value = payload[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        payload[name] = None if value is None else np.asarray(value).tolist()
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ObjectSpaceFrame", "SHAPE_CACHE_KEY_VERSION", "TRELLIS_OBJECT_SPACE_EXTENT",
    "clip_mesh_to_cube", "conservative_mesh_voxel_coords",
    "local_mesh_for_shape_encoder", "mesh_vertices_local", "mesh_vertices_world",
    "object_space_frame", "object_space_points",
    "shape_cache_key",
]
