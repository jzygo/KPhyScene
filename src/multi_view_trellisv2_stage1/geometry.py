"""Geometry helpers for the partial-geometry TRELLIS.2 stage-1 experiment.

The functions in this module intentionally keep the coordinate contract
explicit.  A mesh is first flattened in its GLB scene coordinates, then the
manifest's ``world_from_model`` transform is applied once.  Scene units are
converted to metres, the result is transformed to the first OpenCV camera,
and *only then* the scalar DA3/ground-truth scale is applied.  The local frame
used by the partial and complete clouds is consequently identical.

Heavy packages (``trimesh`` and ``torch``) are imported lazily.  Importing the
module therefore remains useful for configuration and small NumPy-only tests
on machines where the training environment is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import warnings


EPS = 1.0e-8

# Formal Gen/Real2Sim assets are authored in the composed right-handed Y-up
# frame, whereas bbox/camera targets use the dataset right-handed Z-up frame.
# For a column-vector transform this conversion is a *left* multiplication.
Y_UP_TO_Z_UP = np.asarray(
    [[1.0, 0.0, 0.0, 0.0],
     [0.0, 0.0, -1.0, 0.0],
     [0.0, 1.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _torch():
    """Return torch if available, without making it an import requirement."""

    try:
        import torch  # type: ignore

        return torch
    except (ImportError, OSError):
        return None


def _is_torch(value: Any) -> bool:
    torch = _torch()
    return torch is not None and torch.is_tensor(value)


def _as_numpy(value: Any, *, dtype: Any | None = np.float64) -> np.ndarray:
    if _is_torch(value):
        value = value.detach().cpu()
        # NumPy has no bfloat16 dtype on several supported versions.
        if str(getattr(value, "dtype", "")) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def _matrix4(value: Any, name: str = "transform") -> np.ndarray:
    matrix = _as_numpy(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4,4), got {matrix.shape}")
    return matrix


def transform_points(points: Any, transform: Any) -> Any:
    """Apply a homogeneous 4x4 transform to points in row-major storage.

    The manifest uses the column-vector convention ``p' = M @ p``.  Point
    arrays in Python are normally ``[N,3]`` rows, hence the implementation is
    ``p @ M[:3,:3].T + M[:3,3]``.  Leading dimensions are preserved and both
    NumPy and torch tensors are accepted.
    """

    matrix_np = _matrix4(transform)
    if _is_torch(points):
        torch = _torch()
        assert torch is not None
        p = points
        # Integer point tensors are common in tiny voxel tests.  Converting
        # them before constructing the matrix avoids silently truncating a
        # translation/rotation to integer arithmetic.
        if not (p.is_floating_point() or p.is_complex()):
            p = p.float()
        m = torch.as_tensor(matrix_np, device=p.device, dtype=p.dtype)
        return torch.matmul(p, m[:3, :3].transpose(0, 1)) + m[:3, 3]
    p = np.asarray(points)
    if p.shape == () or p.shape[-1] != 3:
        raise ValueError(f"points must end in 3 coordinates, got {p.shape}")
    return np.matmul(p, matrix_np[:3, :3].T) + matrix_np[:3, 3]


apply_transform = transform_points


def inverse_transform(transform: Any) -> np.ndarray:
    """Return the inverse of a homogeneous transform as float64 NumPy."""

    return np.linalg.inv(_matrix4(transform))


def world_points_to_first(
    points_world: Any,
    first_from_world: Any,
    *,
    scene_units: float = 1.0,
) -> Any:
    """Map scene/world points to the first OpenCV camera frame.

    ``points_world`` are interpreted in exporter scene units.  Set
    ``scene_units=scene.units_in_meters`` when using raw mesh or bbox points;
    pass ``1`` when the points have already been converted to metres.
    """

    units = float(scene_units)
    if not np.isfinite(units) or units <= 0.0:
        raise ValueError("scene_units must be finite and positive")
    if _is_torch(points_world):
        return transform_points(points_world * units, first_from_world)
    return transform_points(np.asarray(points_world) * units, first_from_world)


world_to_first = world_points_to_first


def first_points_to_view(points_first: Any, camera_from_first: Any) -> Any:
    """Map first-camera points to a selected camera (the DA3 convention)."""

    return transform_points(points_first, camera_from_first)


@dataclass(frozen=True)
class LocalFrame:
    """Similarity frame used for both partial and complete object clouds."""

    center: Any
    scale: Any
    target_half_extent: float = 0.4

    def to_local(self, points: Any) -> Any:
        if _is_torch(points) or _is_torch(self.center) or _is_torch(self.scale):
            torch = _torch()
            assert torch is not None
            p = points if _is_torch(points) else torch.as_tensor(points)
            c = self.center if _is_torch(self.center) else torch.as_tensor(self.center, device=p.device, dtype=p.dtype)
            s = self.scale if _is_torch(self.scale) else torch.as_tensor(self.scale, device=p.device, dtype=p.dtype)
            return (p - c) / s.clamp_min(1.0e-8)
        return (np.asarray(points) - np.asarray(self.center)) / max(float(self.scale), EPS)

    def from_local(self, points: Any) -> Any:
        if _is_torch(points) or _is_torch(self.center) or _is_torch(self.scale):
            torch = _torch()
            assert torch is not None
            p = points if _is_torch(points) else torch.as_tensor(points)
            c = self.center if _is_torch(self.center) else torch.as_tensor(self.center, device=p.device, dtype=p.dtype)
            s = self.scale if _is_torch(self.scale) else torch.as_tensor(self.scale, device=p.device, dtype=p.dtype)
            return p * s + c
        return np.asarray(points) * float(self.scale) + np.asarray(self.center)


def _resolve_mesh_path(mesh: Any, *, scene_root: str | Path | None = None) -> Path:
    if isinstance(mesh, Mapping):
        model = mesh.get("model", mesh)
        if isinstance(model, Mapping):
            mesh = model.get("path") or model.get("uri")
        else:
            mesh = model
    if mesh is None:
        raise ValueError("mesh path is missing")
    path = Path(str(mesh)).expanduser()
    if not path.is_absolute() and scene_root is not None:
        path = Path(scene_root).expanduser() / path
    return path


def _obj_fallback(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Tiny OBJ reader used only when trimesh is unavailable.

    GLB files still require trimesh; this fallback makes simple geometry unit
    tests independent of the optional package.
    """

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if fields[0] == "v" and len(fields) >= 4:
            vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
        elif fields[0] == "f" and len(fields) >= 4:
            ids: list[int] = []
            for field in fields[1:]:
                # ``f v/vt/vn`` and negative indices are both common.
                token = field.split("/", 1)[0]
                index = int(token)
                ids.append(index - 1 if index > 0 else len(vertices) + index)
            for i in range(1, len(ids) - 1):
                faces.append([ids[0], ids[i], ids[i + 1]])
    if not vertices or not faces:
        raise ValueError(f"OBJ contains no triangle mesh: {path}")
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def load_mesh_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and flatten a mesh/GLB scene, applying node transforms once."""

    mesh_path = Path(path).expanduser()
    try:
        import trimesh  # type: ignore
    except (ImportError, OSError):
        if mesh_path.suffix.lower() == ".obj":
            return _obj_fallback(mesh_path)
        raise ImportError(
            "trimesh is required to load GLB meshes; install the project dependencies"
        )

    loaded = trimesh.load(mesh_path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        vertices = np.asarray(loaded.vertices, dtype=np.float64)
        faces = np.asarray(loaded.faces, dtype=np.int64)
    elif isinstance(loaded, trimesh.Scene):
        parts: list[tuple[np.ndarray, np.ndarray]] = []
        # ``nodes_geometry`` plus graph transforms is the least surprising
        # way to flatten instanced GLBs; ``scene.dump`` can silently apply a
        # transform twice on older trimesh releases.
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geometry = loaded.geometry.get(geometry_name)
            if not isinstance(geometry, trimesh.Trimesh):
                continue
            v = np.asarray(geometry.vertices, dtype=np.float64)
            f = np.asarray(geometry.faces, dtype=np.int64)
            if v.size == 0 or f.size == 0:
                continue
            v = transform_points(v, transform)
            parts.append((v, f))
        # Some trimesh versions expose a scene with no graph nodes for a lone
        # geometry.  Fall back to concatenating its geometry dictionary.
        if not parts:
            for geometry in loaded.geometry.values():
                if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
                    parts.append((np.asarray(geometry.vertices, dtype=np.float64), np.asarray(geometry.faces, dtype=np.int64)))
        if not parts:
            raise ValueError(f"GLB contains no triangle mesh: {mesh_path}")
        vertices_list: list[np.ndarray] = []
        faces_list: list[np.ndarray] = []
        offset = 0
        for v, f in parts:
            vertices_list.append(v)
            faces_list.append(f + offset)
            offset += len(v)
        vertices = np.concatenate(vertices_list, axis=0)
        faces = np.concatenate(faces_list, axis=0)
    else:
        raise TypeError(f"Unsupported mesh payload: {type(loaded).__name__}")

    if vertices.ndim != 2 or vertices.shape[-1] != 3 or faces.ndim != 2 or faces.shape[-1] != 3:
        raise ValueError(f"invalid mesh arrays for {mesh_path}")
    finite_vertices = np.isfinite(vertices).all(axis=1)
    valid_faces = (
        (faces >= 0).all(axis=1)
        & (faces < len(vertices)).all(axis=1)
        & finite_vertices[faces].all(axis=1)
    )
    faces = faces[valid_faces]
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"mesh has no finite triangles: {mesh_path}")
    return vertices, faces


def sample_mesh_surface(
    vertices: Any,
    faces: Any,
    count: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Sample a triangle mesh surface with deterministic area weighting."""

    n = int(count)
    if n < 1:
        raise ValueError("count must be positive")
    v = _as_numpy(vertices, dtype=np.float64)
    f = _as_numpy(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[-1] != 3 or f.ndim != 2 or f.shape[-1] != 3:
        raise ValueError("vertices/faces must have shapes [N,3] and [M,3]")
    tri = v[f]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    valid = np.isfinite(areas) & (areas > EPS)
    if not valid.any():
        # A point-like mesh is still useful as a tiny cloud.
        center = np.nanmean(v, axis=0) if np.isfinite(v).any() else np.zeros(3)
        return np.repeat(np.asarray(center, dtype=np.float32)[None], n, axis=0)
    tri = tri[valid]
    weights = areas[valid]
    weights /= weights.sum()
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(len(tri), size=n, replace=True, p=weights)
    selected = tri[chosen]
    a = np.sqrt(rng.random(n))
    b = rng.random(n)
    # Barycentric coordinates (1-a, a*(1-b), a*b).
    points = (
        selected[:, 0] * (1.0 - a)[:, None]
        + selected[:, 1] * (a * (1.0 - b))[:, None]
        + selected[:, 2] * (a * b)[:, None]
    )
    return points.astype(np.float32, copy=False)


def load_mesh_points(
    mesh: str | Path | Mapping[str, Any],
    count: int = 32768,
    *,
    world_from_model: Any | None = None,
    scene_units: float = 1.0,
    seed: int = 0,
    scene_root: str | Path | None = None,
    axis_conversion: bool | None = None,
    pose_note: str | None = None,
    subset: str | None = None,
    coordinate_system: str | None = None,
) -> np.ndarray:
    """Load, sample and transform a mesh into world metres.

    For a manifest object record, ``world_from_model`` is taken from the
    record when omitted.  GLB node transforms are flattened by
    :func:`load_mesh_arrays`; the record transform is then applied exactly
    once.  No object-level normalization occurs here because the complete
    cloud must retain true scale until it is aligned with DA3 geometry.
    """

    record = mesh if isinstance(mesh, Mapping) else None
    path = _resolve_mesh_path(mesh, scene_root=scene_root)
    vertices, faces = load_mesh_arrays(path)
    points = sample_mesh_surface(vertices, faces, count, seed=seed)
    if world_from_model is None and record is not None:
        # A direct dataset-Z-up pose, present in a few older exports, takes
        # precedence over the composed-Y-up pose.
        world_from_model = record.get("world_from_canonical_model_dataset_z_up")
        if world_from_model is None:
            world_from_model = record.get("world_from_model")
        if axis_conversion is None:
            axis_conversion = _record_needs_axis_conversion(record)
        pose_note = pose_note or str(record.get("pose_note") or "")
        subset = subset or str(record.get("subset") or "")
        coordinate_system = coordinate_system or str(record.get("coordinate_system") or "")
    if world_from_model is not None:
        if axis_conversion is None:
            axis_conversion = _needs_axis_conversion(
                subset=subset,
                coordinate_system=coordinate_system,
                pose_note=pose_note,
            )
        if axis_conversion:
            world_from_model = Y_UP_TO_Z_UP @ _matrix4(world_from_model, "world_from_model")
        points = np.asarray(transform_points(points, world_from_model), dtype=np.float32)
    units = float(scene_units)
    if not np.isfinite(units) or units <= 0.0:
        raise ValueError("scene_units must be finite and positive")
    return (points * units).astype(np.float32, copy=False)


mesh_to_world_points = load_mesh_points


def _needs_axis_conversion(
    *,
    subset: str | None = None,
    coordinate_system: str | None = None,
    pose_note: str | None = None,
) -> bool:
    """Whether a raw manifest pose maps a Y-up composed GLB to Z-up data."""

    subset_value = str(subset or "").lower()
    system = str(coordinate_system or "").lower()
    note = str(pose_note or "").lower()
    if "world_from_canonical_model_dataset_z_up" in note:
        return False
    if "composed_glb_right_handed_y_up" in system:
        return True
    # Current formal Gen/Real2Sim exports always carry composed Y-up poses,
    # including Infinigen records whose matrix is identity because the cached
    # GLB itself is already in composed scene coordinates.
    if subset_value in {"gen", "real2sim"}:
        return True
    if "y_up" in note or "y-up" in note or "composed" in note:
        return True
    return False


def _record_needs_axis_conversion(record: Mapping[str, Any]) -> bool:
    if record.get("world_from_canonical_model_dataset_z_up") is not None:
        return False
    return _needs_axis_conversion(
        subset=record.get("subset"),
        coordinate_system=record.get("coordinate_system"),
        pose_note=record.get("pose_note"),
    )


def mesh_points_world(
    mesh: str | Path | Mapping[str, Any],
    world_from_model: Any | None = None,
    *,
    point_count: int = 32768,
    count: int | None = None,
    scene_units: float = 1.0,
    seed: int = 0,
    pose_note: str = "",
    subset: str | None = None,
    coordinate_system: str | None = None,
    axis_conversion: bool | None = None,
    scene_root: str | Path | None = None,
) -> np.ndarray:
    """Compatibility wrapper used by ``multi_view_trellisv2_stage1.dataset``.

    ``world_from_model`` in current formal Gen/Real2Sim manifests is a pose
    in the composed Y-up frame, so the default wrapper applies
    ``Y_UP_TO_Z_UP @ world_from_model``.  Pass ``axis_conversion=False`` for a
    pose already expressed in dataset Z-up coordinates.
    """

    if count is not None:
        point_count = int(count)
    record = mesh if isinstance(mesh, Mapping) else None
    if world_from_model is None and record is not None:
        world_from_model = record.get("world_from_model")
        if record.get("world_from_canonical_model_dataset_z_up") is not None:
            world_from_model = record["world_from_canonical_model_dataset_z_up"]
            if axis_conversion is None:
                axis_conversion = False
        pose_note = pose_note or str(record.get("pose_note") or "")
        subset = subset or record.get("subset")
        coordinate_system = coordinate_system or record.get("coordinate_system")
    if axis_conversion is None:
        # The compatibility call has no scene mapping, but its caller is the
        # formal stage1 dataset and supplies the pose note.  Treat a missing
        # note as the current Gen/Real2Sim convention for safety; explicit
        # callers can disable this with axis_conversion=False.
        axis_conversion = _needs_axis_conversion(
            subset=subset or "gen",
            coordinate_system=coordinate_system,
            pose_note=pose_note,
        )
    return load_mesh_points(
        mesh,
        point_count,
        world_from_model=world_from_model,
        scene_units=scene_units,
        seed=seed,
        scene_root=scene_root,
        axis_conversion=axis_conversion,
        pose_note=pose_note,
        subset=subset,
        coordinate_system=coordinate_system,
    )


def _resize_nearest(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if tuple(array.shape) == tuple(shape):
        return array
    h, w = shape
    y = np.minimum((np.arange(h) * array.shape[0] / h).astype(np.int64), array.shape[0] - 1)
    x = np.minimum((np.arange(w) * array.shape[1] / w).astype(np.int64), array.shape[1] - 1)
    return array[np.ix_(y, x)]


def unproject_masked_depth(
    depth: Any,
    mask: Any,
    intrinsic: Any,
    camera_from_first: Any,
    *,
    max_points: int = 4096,
    seed: int = 0,
    depth_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject one masked camera-Z depth image into first-camera points.

    ``camera_from_first`` maps first-camera points to the view.  The returned
    points therefore use ``R.T @ (p_view - t)``; using the inverse relation is
    a common source of a mirrored/translated complete-vs-partial mismatch.
    The second return value contains sampled ``(u,v)`` pixels.
    """

    d = _as_numpy(depth, dtype=np.float64)
    m = _as_numpy(mask, dtype=None)
    if d.ndim != 2 or m.shape != d.shape:
        raise ValueError("depth and mask must be matching [H,W] arrays")
    k = _as_numpy(intrinsic, dtype=np.float64)
    if k.shape != (3, 3):
        raise ValueError("intrinsic must have shape (3,3)")
    camera = _matrix4(camera_from_first, "camera_from_first")
    scale = float(depth_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("depth_scale must be finite and positive")
    valid = m.astype(bool) & np.isfinite(d) & (d * scale > EPS)
    y, x = np.nonzero(valid)
    if len(x) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    if int(max_points) > 0 and len(x) > int(max_points):
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(len(x), size=int(max_points), replace=False)
        x, y = x[chosen], y[chosen]
    z = d[y, x] * scale
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    camera_points = np.stack(((x - cx) * z / max(fx, EPS), (y - cy) * z / max(fy, EPS), z), axis=-1)
    rotation = camera[:3, :3]
    translation = camera[:3, 3]
    first = (camera_points - translation) @ rotation
    pixels = np.stack((x.astype(np.float64), y.astype(np.float64)), axis=-1)
    finite = np.isfinite(first).all(axis=1)
    return first[finite].astype(np.float32, copy=False), pixels[finite].astype(np.float32, copy=False)


unproject_depth = unproject_masked_depth


def merge_partial_views(
    depths: Sequence[Any],
    masks: Sequence[Any],
    intrinsics: Sequence[Any] | np.ndarray,
    cameras_from_first: Sequence[Any] | np.ndarray,
    *,
    max_points_per_view: int = 4096,
    seed: int = 0,
    depth_scales: Sequence[float] | float = 1.0,
    return_view_ids: bool = False,
) -> Any:
    """Merge masked depth clouds from selected views in first-camera space."""

    if not (len(depths) == len(masks) == len(intrinsics) == len(cameras_from_first)):
        raise ValueError("depths, masks, intrinsics and camera transforms must align")
    if np.isscalar(depth_scales):
        scales = [float(depth_scales)] * len(depths)
    else:
        scales = [float(v) for v in depth_scales]
    if len(scales) != len(depths):
        raise ValueError("depth_scales must be scalar or one value per view")
    parts: list[np.ndarray] = []
    pixel_parts: list[np.ndarray] = []
    view_parts: list[np.ndarray] = []
    for index, (depth, mask, intrinsic, camera, scale) in enumerate(zip(depths, masks, intrinsics, cameras_from_first, scales)):
        # Masks are often retained at RGB resolution while DA3 depth is
        # smaller.  Nearest resizing preserves instance IDs exactly.
        mask_array = _as_numpy(mask, dtype=None)
        depth_array = _as_numpy(depth, dtype=np.float64)
        if mask_array.shape != depth_array.shape:
            mask_array = _resize_nearest(mask_array, tuple(depth_array.shape))
        points, pixels = unproject_masked_depth(
            depth_array,
            mask_array,
            intrinsic,
            camera,
            max_points=max_points_per_view,
            seed=int(seed) + index * 1009,
            depth_scale=scale,
        )
        if len(points):
            parts.append(points)
            pixel_parts.append(pixels)
            view_parts.append(np.full((len(points),), index, dtype=np.int32))
    if parts:
        merged = np.concatenate(parts, axis=0)
        pixels = np.concatenate(pixel_parts, axis=0)
        view_ids = np.concatenate(view_parts, axis=0)
    else:
        merged = np.empty((0, 3), dtype=np.float32)
        pixels = np.empty((0, 2), dtype=np.float32)
        view_ids = np.empty((0,), dtype=np.int32)
    if return_view_ids:
        return merged, pixels, view_ids
    return merged


partial_cloud_from_views = merge_partial_views


def estimate_da3_to_gt_scale(
    da3_depths: Sequence[Any],
    gt_depths: Sequence[Any],
    masks: Sequence[Any] | None = None,
    *,
    foreground_ids: Iterable[int] | None = None,
    min_pixels: int = 32,
    gt_depth_scale: float | Sequence[float] | None = None,
) -> float | None:
    """Estimate the robust scalar ``DA3 depth / GT depth`` ratio.

    The ratio is the exponential of the median log-ratio over valid pixels,
    matching depth-to-translation v2.  Integer GT depth can be supplied with
    ``gt_depth_scale=0.001`` for millimetre PNGs.  When omitted, integer GT
    arrays are recognised as formal uint16 millimetre products and receive
    that conversion automatically; floating arrays are assumed to be metres.
    """

    if len(da3_depths) != len(gt_depths):
        raise ValueError("da3_depths and gt_depths must have equal lengths")
    if masks is not None and len(masks) != len(da3_depths):
        raise ValueError("masks must match depth view count")
    if gt_depth_scale is None:
        scales = [
            0.001 if np.issubdtype(_as_numpy(value, dtype=None).dtype, np.integer) else 1.0
            for value in gt_depths
        ]
    elif np.isscalar(gt_depth_scale):
        scales = [float(gt_depth_scale)] * len(gt_depths)
    else:
        scales = [float(v) for v in gt_depth_scale]
    if len(scales) != len(gt_depths):
        raise ValueError("gt_depth_scale must be scalar or one value per view")
    logs: list[np.ndarray] = []
    for index, (predicted, truth, scale) in enumerate(zip(da3_depths, gt_depths, scales)):
        p = _as_numpy(predicted, dtype=np.float64)
        g = _as_numpy(truth, dtype=np.float64) * scale
        if p.ndim != 2 or g.ndim != 2:
            raise ValueError("depth arrays must be 2D")
        if g.shape != p.shape:
            g = _resize_nearest(g, tuple(p.shape))
        if masks is None:
            valid_mask = np.ones(p.shape, dtype=bool)
        else:
            mask = _as_numpy(masks[index], dtype=None)
            if mask.shape != p.shape:
                mask = _resize_nearest(mask, tuple(p.shape))
            if foreground_ids is None:
                valid_mask = mask.astype(bool)
            else:
                valid_mask = np.isin(mask, tuple(int(v) for v in foreground_ids))
        valid = valid_mask & np.isfinite(p) & np.isfinite(g) & (p > EPS) & (g > EPS)
        if valid.any():
            values = np.log(p[valid] / g[valid])
            values = values[np.isfinite(values)]
            if len(values):
                logs.append(values)
    if not logs:
        return None
    values = np.concatenate(logs)
    if len(values) < int(min_pixels):
        return None
    ratio = float(np.exp(np.median(values)))
    return ratio if np.isfinite(ratio) and ratio > 0.0 else None


da3_over_gt_scale = estimate_da3_to_gt_scale


def gt_first_to_da3_first(
    points_first_gt: Any,
    gt_camera_from_first: Any,
    gt_intrinsics: Any,
    da3_camera_from_first: Any,
    da3_intrinsics: Any,
    da3_scale: float,
    *,
    visible_views: Sequence[bool] | None = None,
    view_index: int | None = None,
) -> Any:
    """Rebase GT first-camera points into the DA3 gauge.

    Geometry supervision supplies ``view_index``: one affine transform with
    an exact selected-view inverse. Omitting it preserves the historical
    per-coordinate median used by the separately trained DTT centre targets.
    The median path must not be used for topology-bearing geometry targets.
    """

    rho = float(da3_scale)
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("da3_scale must be finite and positive")
    gt_c = _as_numpy(gt_camera_from_first, dtype=np.float64)
    gt_k = _as_numpy(gt_intrinsics, dtype=np.float64)
    da3_c = _as_numpy(da3_camera_from_first, dtype=np.float64)
    da3_k = _as_numpy(da3_intrinsics, dtype=np.float64)
    if gt_c.ndim != 3 or gt_c.shape[1:] != (4, 4):
        raise ValueError("gt_camera_from_first must have shape [V,4,4]")
    views = int(gt_c.shape[0])
    if gt_k.shape != (views, 3, 3) or da3_c.shape != (views, 4, 4) or da3_k.shape != (views, 3, 3):
        raise ValueError("GT and DA3 camera/intrinsic tensors must share view count")
    active = np.ones((views,), dtype=bool) if visible_views is None else np.asarray(visible_views, dtype=bool)
    if active.shape != (views,):
        raise ValueError("visible_views must have one flag per camera")
    if view_index is not None:
        index = int(view_index)
        if index < 0 or index >= views or not active[index]:
            raise ValueError("geometry view_index must select a visible camera")
        active = np.zeros(views, dtype=bool)
        active[index] = True
    chosen = np.flatnonzero(active)
    if len(chosen) == 0:
        return points_first_gt * rho

    # ``torch.quantile`` rejects an empty point dimension, while an empty
    # cloud is a valid intermediate result (for example after visibility
    # clipping).  Preserve its shape and dtype instead of failing below.
    if _is_torch(points_first_gt) and points_first_gt.numel() == 0:
        return points_first_gt * rho

    # p_da3_view = rho * inv(K_da3) * K_gt * p_gt_view.
    image_rebase = np.stack(
        [rho * (np.linalg.inv(da3_k[i]) @ gt_k[i]) for i in chosen],
        axis=0,
    )
    if _is_torch(points_first_gt):
        torch = _torch()
        assert torch is not None
        p = points_first_gt
        dtype = p.dtype
        device = p.device
        gt_cam = torch.as_tensor(gt_c[chosen], device=device, dtype=dtype)
        da3_cam = torch.as_tensor(da3_c[chosen], device=device, dtype=dtype)
        image_map = torch.as_tensor(image_rebase, device=device, dtype=dtype)
        # [V,N,3], using row-vector storage throughout.
        view_gt = torch.einsum("...nj,vij->v...ni", p, gt_cam[:, :3, :3]) + gt_cam[:, None, :3, 3]
        view_da3 = torch.einsum("v...nj,vij->v...ni", view_gt, image_map)
        first_da3 = torch.einsum(
            "v...nj,vji->v...ni",
            view_da3 - da3_cam[:, None, :3, 3],
            da3_cam[:, :3, :3],
        )
        # NumPy/DTT median averages the two middle candidates for an even
        # number of views; ``torch.median`` instead chooses the lower one.
        # ``quantile(.5)`` preserves the DTT target construction exactly.
        return torch.quantile(first_da3.float(), 0.5, dim=0).to(dtype=dtype)

    p = np.asarray(points_first_gt, dtype=np.float64)
    candidates: list[np.ndarray] = []
    for local_index, view_index in enumerate(chosen.tolist()):
        view_gt = transform_points(p, gt_c[view_index])
        view_da3 = np.matmul(view_gt, image_rebase[local_index].T)
        rotation = da3_c[view_index, :3, :3]
        translation = da3_c[view_index, :3, 3]
        candidates.append(np.matmul(view_da3 - translation, rotation))
    result = np.median(np.stack(candidates, axis=0), axis=0)
    return result.astype(np.float32, copy=False)


def da3_first_to_gt_first(
    points_da3: Any,
    gt_camera_from_first: Any,
    gt_intrinsics: Any,
    da3_camera_from_first: Any,
    da3_intrinsics: Any,
    da3_scale: float,
    *,
    view_index: int = 0,
) -> Any:
    """Invert the DA3/GT camera rebase in one selected view.

    This exactly inverts ``gt_first_to_da3_first(..., view_index=...)``.
    Geometry targets and exports must use the same selected view. The legacy
    DTT median path has no such inverse.
    """

    rho = float(da3_scale)
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("da3_scale must be finite and positive")
    gt_c = _as_numpy(gt_camera_from_first, dtype=np.float64)
    da_c = _as_numpy(da3_camera_from_first, dtype=np.float64)
    gt_k = _as_numpy(gt_intrinsics, dtype=np.float64)
    da_k = _as_numpy(da3_intrinsics, dtype=np.float64)
    if gt_c.ndim != 3 or gt_c.shape[-2:] != (4, 4):
        raise ValueError("gt_camera_from_first must have shape [V,4,4]")
    views = int(gt_c.shape[0])
    if da_c.shape != gt_c.shape or gt_k.shape != (views, 3, 3) or da_k.shape != gt_k.shape:
        raise ValueError("GT/DA3 camera and intrinsic tensors must share view count")
    index = int(view_index)
    if index < 0 or index >= views:
        raise IndexError(f"view_index {index} is outside [0,{views})")
    p = _as_numpy(points_da3, dtype=np.float64)
    if p.shape == () or p.shape[-1] != 3:
        raise ValueError("points_da3 must end in 3 coordinates")
    da_view = transform_points(p, da_c[index])
    inverse_map = (1.0 / rho) * (np.linalg.inv(gt_k[index]) @ da_k[index])
    gt_view = np.matmul(np.asarray(da_view, dtype=np.float64), inverse_map.T)
    gt_first = np.matmul(
        gt_view - gt_c[index, :3, 3],
        gt_c[index, :3, :3],
    )
    if _is_torch(points_da3):
        torch = _torch()
        assert torch is not None
        return torch.as_tensor(gt_first, device=points_da3.device, dtype=points_da3.dtype)
    return gt_first.astype(np.float32, copy=False)


def da3_first_to_world(
    points_da3: Any,
    world_from_first: Any,
    *,
    rho: float = 1.0,
    gt_camera_from_first: Any | None = None,
    gt_intrinsics: Any | None = None,
    da3_camera_from_first: Any | None = None,
    da3_intrinsics: Any | None = None,
    view_index: int = 0,
) -> Any:
    """Map DA3-first points back to metric world coordinates.

    When the four camera tensors are supplied, the selected-view inverse
    rebase above is used.  Otherwise the historical scalar ``points/rho``
    gauge is applied.  ``world_from_first`` is always applied last.
    """

    values = (gt_camera_from_first, gt_intrinsics, da3_camera_from_first, da3_intrinsics)
    if any(value is not None for value in values) and not all(value is not None for value in values):
        raise ValueError("camera rebase requires all four GT/DA3 camera and intrinsic tensors")
    if all(value is not None for value in values):
        first = da3_first_to_gt_first(
            points_da3,
            gt_camera_from_first,
            gt_intrinsics,
            da3_camera_from_first,
            da3_intrinsics,
            rho,
            view_index=view_index,
        )
    else:
        first = points_da3 / float(rho)
    return transform_points(first, world_from_first)


def world_points_to_da3_first(
    points_world: Any,
    first_from_world: Any,
    da3_scale: float,
    *,
    scene_units: float = 1.0,
    gt_camera_from_first: Any | None = None,
    gt_intrinsics: Any | None = None,
    da3_camera_from_first: Any | None = None,
    da3_intrinsics: Any | None = None,
    visible_views: Sequence[bool] | None = None,
    view_index: int | None = None,
    image_shape: tuple[int, int] | None = None,
) -> Any:
    """Map world points to DA3 first-camera space, with camera rebase if given."""

    first = world_points_to_first(points_world, first_from_world, scene_units=scene_units)
    camera_values = (gt_camera_from_first, gt_intrinsics, da3_camera_from_first, da3_intrinsics)
    if all(value is not None for value in camera_values):
        if image_shape is not None and view_index is not None:
            raise ValueError("an affine geometry rebase cannot use point-wise image gating")
        if image_shape is not None:
            # The point-wise warp applies the same projection/depth validity
            # gate as DTT's target construction, so mesh points outside a
            # selected camera's raster cannot skew the median rebase.
            return warp_points_to_da3_first(
                first,
                gt_camera_from_first,
                gt_intrinsics,
                da3_camera_from_first,
                da3_intrinsics,
                da3_scale,
                image_shape=image_shape,
                view_mask=visible_views,
            )
        return gt_first_to_da3_first(
            first,
            gt_camera_from_first,
            gt_intrinsics,
            da3_camera_from_first,
            da3_intrinsics,
            da3_scale,
            visible_views=visible_views,
            view_index=view_index,
        )
    return first * float(da3_scale)


def decode_predicted_center(
    predicted_local: Any,
    partial_center: Any,
    partial_scale: Any,
) -> Any:
    """Decode the frozen DTT head's local centre into DA3-first coordinates."""

    if _is_torch(predicted_local) or _is_torch(partial_center) or _is_torch(partial_scale):
        torch = _torch()
        assert torch is not None
        p = predicted_local if _is_torch(predicted_local) else torch.as_tensor(predicted_local)
        c = partial_center if _is_torch(partial_center) else torch.as_tensor(partial_center, device=p.device, dtype=p.dtype)
        s = partial_scale if _is_torch(partial_scale) else torch.as_tensor(partial_scale, device=p.device, dtype=p.dtype)
        return c + p * s
    return np.asarray(partial_center) + np.asarray(predicted_local) * np.asarray(partial_scale)


predicted_local_to_da3 = decode_predicted_center


def normalize_partial_cloud(
    points_da3: Any,
    predicted_center: Any,
    *,
    target_half_extent: float = 0.4,
    min_scale: float = 1.0e-6,
    return_frame: bool = False,
) -> Any:
    """Recenter a partial cloud at the predicted centre and scale to ±0.4.

    The scale is isotropic and is computed from the largest absolute centred
    coordinate.  No independent full-cloud normalization is performed.  The
    same ``center`` and ``scale`` must be passed to
    :func:`align_full_points_to_local`.
    """

    extent = float(target_half_extent)
    if not np.isfinite(extent) or extent <= 0.0:
        raise ValueError("target_half_extent must be finite and positive")
    floor = float(min_scale)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("min_scale must be finite and positive")
    if _is_torch(points_da3) or _is_torch(predicted_center):
        torch = _torch()
        assert torch is not None
        p = points_da3 if _is_torch(points_da3) else torch.as_tensor(points_da3)
        c = predicted_center if _is_torch(predicted_center) else torch.as_tensor(predicted_center, device=p.device, dtype=p.dtype)
        centred = p - c
        finite = torch.isfinite(centred).all(dim=-1)
        if bool(finite.any()):
            scale = centred[finite].abs().amax().clamp_min(floor) / extent
        else:
            scale = torch.as_tensor(1.0, device=p.device, dtype=p.dtype)
        local = centred / scale
        # Keep invalid points out of the source geometry; an empty result is
        # preferable to a NaN latent.
        local = local[finite]
        frame = LocalFrame(c, scale, extent)
        return (local, frame) if return_frame else (local, c, scale)
    p = np.asarray(points_da3, dtype=np.float32)
    c = np.asarray(predicted_center, dtype=np.float32).reshape(3)
    centred = p - c
    finite = np.isfinite(centred).all(axis=-1)
    if finite.any():
        scale = max(float(np.abs(centred[finite]).max()) / extent, floor)
    else:
        scale = 1.0
    local = (centred[finite] / scale).astype(np.float32, copy=False)
    frame = LocalFrame(c, scale, extent)
    return (local, frame) if return_frame else (local, c, scale)


normalize_partial = normalize_partial_cloud


def normalize_partial_by_predicted_center(
    points_da3: Any,
    predicted_center: Any,
    *,
    bound: float = 0.4,
    target_half_extent: float | None = None,
    min_scale: float = 1.0e-6,
) -> tuple[Any, Any]:
    """Return ``(local_points, isotropic_scale)`` for the dataset adapter.

    This compact two-value API mirrors the call site in ``dataset.py``; the
    richer :func:`normalize_partial_cloud` additionally returns the chosen
    centre for callers that need a :class:`LocalFrame`.
    """

    extent = float(bound if target_half_extent is None else target_half_extent)
    local, center, scale = normalize_partial_cloud(
        points_da3,
        predicted_center,
        target_half_extent=extent,
        min_scale=min_scale,
    )
    del center
    return local, scale


def align_full_points_to_local(
    points_world: Any,
    first_from_world: Any,
    da3_scale: float,
    predicted_center_da3: Any,
    local_scale: Any,
    *,
    scene_units: float = 1.0,
    clip_bound: float = 0.5,
    return_mask: bool = False,
) -> Any:
    """Transform true mesh points to DA3/local coordinates and clip bounds.

    Order is intentionally fixed: world scene units → first camera metres →
    DA3 scalar gauge → predicted-centre subtraction → partial-cloud scale.
    Points outside the closed ``[-clip_bound, clip_bound]`` cube are dropped.
    """

    rho = float(da3_scale)
    bound = float(clip_bound)
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("da3_scale must be finite and positive")
    if not np.isfinite(bound) or bound <= 0.0:
        raise ValueError("clip_bound must be finite and positive")
    first = world_points_to_first(points_world, first_from_world, scene_units=scene_units)
    if _is_torch(first) or _is_torch(predicted_center_da3) or _is_torch(local_scale):
        torch = _torch()
        assert torch is not None
        p = first if _is_torch(first) else torch.as_tensor(first)
        center = predicted_center_da3 if _is_torch(predicted_center_da3) else torch.as_tensor(predicted_center_da3, device=p.device, dtype=p.dtype)
        scale = local_scale if _is_torch(local_scale) else torch.as_tensor(local_scale, device=p.device, dtype=p.dtype)
        da3 = p * rho
        local = (da3 - center) / scale.clamp_min(1.0e-8)
        keep = torch.isfinite(local).all(dim=-1) & (local.abs() <= bound).all(dim=-1)
        if return_mask:
            return local[keep], da3[keep], keep
        return local[keep]
    da3 = np.asarray(first, dtype=np.float32) * rho
    center = np.asarray(predicted_center_da3, dtype=np.float32)
    scale = max(float(np.asarray(local_scale)), 1.0e-8)
    local = (da3 - center) / scale
    keep = np.isfinite(local).all(axis=-1) & (np.abs(local) <= bound).all(axis=-1)
    if return_mask:
        return local[keep].astype(np.float32, copy=False), da3[keep].astype(np.float32, copy=False), keep
    return local[keep].astype(np.float32, copy=False)


full_world_to_local = align_full_points_to_local


def align_full_to_partial_frame(
    points_da3: Any,
    predicted_center_da3: Any,
    partial_scale: Any,
    *,
    clip_bound: float = 0.5,
) -> Any:
    """Map DA3 points into the predicted-centre local frame and clip them."""

    if _is_torch(points_da3) or _is_torch(predicted_center_da3) or _is_torch(partial_scale):
        torch = _torch()
        assert torch is not None
        p = points_da3 if _is_torch(points_da3) else torch.as_tensor(points_da3)
        center = predicted_center_da3 if _is_torch(predicted_center_da3) else torch.as_tensor(predicted_center_da3, device=p.device, dtype=p.dtype)
        scale = partial_scale if _is_torch(partial_scale) else torch.as_tensor(partial_scale, device=p.device, dtype=p.dtype)
        local = (p - center) / scale.clamp_min(1.0e-8)
        keep = torch.isfinite(local).all(dim=-1) & (local.abs() <= float(clip_bound)).all(dim=-1)
        return local[keep]
    p = np.asarray(points_da3, dtype=np.float32)
    center = np.asarray(predicted_center_da3, dtype=np.float32)
    scale = max(float(np.asarray(partial_scale)), 1.0e-8)
    local = (p - center) / scale
    keep = np.isfinite(local).all(axis=-1) & (np.abs(local) <= float(clip_bound)).all(axis=-1)
    return local[keep].astype(np.float32, copy=False)


def warp_points_to_da3_first(
    points_first: Any,
    gt_camera_from_first: Any,
    gt_intrinsics: Any,
    da3_camera_from_first: Any,
    da3_intrinsics: Any,
    da3_over_gt_scale: float,
    *,
    image_shape: tuple[int, int] | None = None,
    view_mask: Sequence[bool] | None = None,
    return_valid: bool = False,
) -> Any:
    """Warp metric first-camera points into the DA3 first-camera gauge.

    A scalar ``rho`` is exact only when the two cameras have identical
    intrinsics and relative poses.  DTT-v2's target path instead projects a
    point with the formal GT camera, re-unprojects its ``rho*z`` depth with
    DA3 intrinsics, and applies the inverse DA3 relative pose.  This function
    applies that same operation to every mesh point and takes the median over
    valid selected views.  Points with no valid projection fall back to the
    scalar ``rho * points_first`` map.
    """

    p = _as_numpy(points_first, dtype=np.float64)
    if p.ndim != 2 or p.shape[-1] != 3:
        raise ValueError("points_first must have shape [N,3]")
    gt_cam = _as_numpy(gt_camera_from_first, dtype=np.float64)
    da_cam = _as_numpy(da3_camera_from_first, dtype=np.float64)
    gt_k = _as_numpy(gt_intrinsics, dtype=np.float64)
    da_k = _as_numpy(da3_intrinsics, dtype=np.float64)
    if gt_cam.ndim != 3 or gt_cam.shape[-2:] != (4, 4):
        raise ValueError("gt_camera_from_first must have shape [V,4,4]")
    if da_cam.shape != gt_cam.shape or gt_k.shape != (len(gt_cam), 3, 3) or da_k.shape != gt_k.shape:
        raise ValueError("GT/DA3 cameras and intrinsics must have matching view shapes")
    rho = float(da3_over_gt_scale)
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("da3_over_gt_scale must be finite and positive")
    active = np.ones((len(gt_cam),), dtype=bool) if view_mask is None else np.asarray(view_mask, dtype=bool).reshape(-1)
    if active.size != len(gt_cam):
        raise ValueError("view_mask must contain one entry per view")
    candidates = np.full((len(gt_cam), len(p), 3), np.nan, dtype=np.float64)
    h = w = None
    if image_shape is not None:
        h, w = int(image_shape[0]), int(image_shape[1])
    for index in np.flatnonzero(active):
        gt_view = transform_points(p, gt_cam[index])
        z_gt = gt_view[:, 2]
        homogeneous = gt_view @ gt_k[index].T
        valid = np.isfinite(gt_view).all(axis=1) & np.isfinite(homogeneous).all(axis=1) & (z_gt > EPS)
        uv = np.zeros((len(p), 2), dtype=np.float64)
        uv[valid] = homogeneous[valid, :2] / np.maximum(homogeneous[valid, 2:3], EPS)
        if h is not None and w is not None:
            valid &= (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h))
        z_da3 = z_gt * rho
        da_view = np.stack(
            (
                (uv[:, 0] - da_k[index, 0, 2]) * z_da3 / max(float(da_k[index, 0, 0]), EPS),
                (uv[:, 1] - da_k[index, 1, 2]) * z_da3 / max(float(da_k[index, 1, 1]), EPS),
                z_da3,
            ),
            axis=-1,
        )
        da_first = (da_view - da_cam[index, :3, 3]) @ da_cam[index, :3, :3]
        da_first[~valid] = np.nan
        candidates[index] = da_first
    # ``nanmedian`` warns for a point that is outside every selected raster;
    # those points intentionally use the scalar fallback below, so suppress
    # only this expected warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warped = np.nanmedian(candidates, axis=0)
    missing = ~np.isfinite(warped).all(axis=1)
    if missing.any():
        warped[missing] = p[missing] * rho
    warped = warped.astype(np.float32, copy=False)
    valid_count = np.isfinite(candidates).all(axis=-1).sum(axis=0).astype(np.int16)
    if return_valid:
        return warped, valid_count
    return warped


warp_gt_points_to_da3 = warp_points_to_da3_first


def bbox_center_to_da3(
    bbox_or_record: Any,
    first_from_world: Any,
    da3_scale: float = 1.0,
    *,
    scene_units: float = 1.0,
) -> Any:
    """Convert a manifest bbox centre to DA3 first-camera coordinates."""

    bbox = bbox_or_record
    if isinstance(bbox_or_record, Mapping):
        bbox = bbox_or_record.get("bbox_9dof_dataset_z_up")
    values = _as_numpy(bbox, dtype=np.float64).reshape(-1)
    if values.size < 3:
        raise ValueError("bbox must contain at least three centre coordinates")
    first = world_points_to_first(values[:3], first_from_world, scene_units=scene_units)
    return first * float(da3_scale)


def voxelize_points(
    points_local: Any,
    *,
    resolution: int = 64,
    bound: float = 0.5,
    channel_first: bool = False,
) -> Any:
    """Voxelize points in a bounded cube into a dense occupancy grid.

    Upper-bound points are clamped to the final cell, while points outside the
    closed cube are discarded.  NumPy inputs return ``float32`` arrays;
    torch inputs return tensors on the original device.
    """

    size = int(resolution)
    extent = float(bound)
    if size < 1 or not np.isfinite(extent) or extent <= 0.0:
        raise ValueError("resolution must be positive and bound must be finite")
    if _is_torch(points_local):
        torch = _torch()
        assert torch is not None
        p = points_local
        if p.ndim < 2 or p.shape[-1] != 3:
            raise ValueError("points_local must end in 3 coordinates")
        flat = p.reshape(-1, 3).float()
        finite = torch.isfinite(flat).all(dim=-1)
        inside = finite & (flat >= -extent).all(dim=-1) & (flat <= extent).all(dim=-1)
        coords = torch.floor((flat[inside] + extent) / (2.0 * extent) * size).long().clamp(0, size - 1)
        occupancy = torch.zeros((size, size, size), device=p.device, dtype=torch.float32)
        if coords.numel():
            occupancy[coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0
        return occupancy.unsqueeze(0) if channel_first else occupancy
    p = np.asarray(points_local, dtype=np.float64)
    if p.ndim < 2 or p.shape[-1] != 3:
        raise ValueError("points_local must end in 3 coordinates")
    flat = p.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=-1)
    inside = finite & (flat >= -extent).all(axis=-1) & (flat <= extent).all(axis=-1)
    coords = np.floor((flat[inside] + extent) / (2.0 * extent) * size).astype(np.int64)
    coords = np.clip(coords, 0, size - 1)
    occupancy = np.zeros((size, size, size), dtype=np.float32)
    if len(coords):
        occupancy[coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0
    return occupancy[None] if channel_first else occupancy


voxelize_64 = voxelize_points
points_to_occupancy = voxelize_points


def downsample_support(
    occupancy: Any,
    *,
    latent_resolution: int = 16,
    mode: str = "max",
) -> Any:
    """Reduce a 64³ occupancy grid to latent-grid support/confidence."""

    target = int(latent_resolution)
    if target < 1:
        raise ValueError("latent_resolution must be positive")
    if mode not in {"max", "mean", "sum"}:
        raise ValueError("mode must be max, mean or sum")
    if _is_torch(occupancy):
        torch = _torch()
        assert torch is not None
        x = occupancy
        original_ndim = x.ndim
        if original_ndim == 3:
            x = x[None, None]
        elif original_ndim == 4:
            x = x[None] if x.shape[0] != 1 else x[:, None]
        elif original_ndim != 5:
            raise ValueError("occupancy must have rank 3, 4 or 5")
        if x.shape[-1] != x.shape[-2] or x.shape[-1] != x.shape[-3] or x.shape[-1] % target:
            raise ValueError("occupancy resolution must be divisible by latent_resolution")
        factor = x.shape[-1] // target
        x = x.reshape(x.shape[0], x.shape[1], target, factor, target, factor, target, factor)
        if mode == "max":
            y = x.amax(dim=(3, 5, 7))
        elif mode == "sum":
            y = x.sum(dim=(3, 5, 7))
        else:
            y = x.mean(dim=(3, 5, 7))
        if original_ndim == 3:
            return y[0, 0]
        if original_ndim == 4:
            return y[0]
        return y
    x = np.asarray(occupancy)
    original_ndim = x.ndim
    if original_ndim == 3:
        x = x[None, None]
    elif original_ndim == 4:
        x = x[None] if x.shape[0] != 1 else x[:, None]
    elif original_ndim != 5:
        raise ValueError("occupancy must have rank 3, 4 or 5")
    if x.shape[-1] != x.shape[-2] or x.shape[-1] != x.shape[-3] or x.shape[-1] % target:
        raise ValueError("occupancy resolution must be divisible by latent_resolution")
    factor = x.shape[-1] // target
    y = x.reshape(x.shape[0], x.shape[1], target, factor, target, factor, target, factor)
    if mode == "max":
        y = y.max(axis=(3, 5, 7))
    elif mode == "sum":
        y = y.sum(axis=(3, 5, 7))
    else:
        y = y.mean(axis=(3, 5, 7))
    if original_ndim == 3:
        return y[0, 0]
    if original_ndim == 4:
        return y[0]
    return y


support_grid = downsample_support
occupancy_support = downsample_support


def prepare_object_geometry(
    partial_points_da3: Any,
    predicted_center_da3: Any,
    mesh: str | Path | Mapping[str, Any],
    first_from_world: Any,
    *,
    da3_scale: float = 1.0,
    scene_units: float = 1.0,
    mesh_points: int = 32768,
    partial_bound: float = 0.4,
    clip_bound: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Convenience pipeline returning aligned partial/full clouds and support."""

    partial_local, center, scale = normalize_partial_cloud(
        partial_points_da3,
        predicted_center_da3,
        target_half_extent=partial_bound,
    )
    full_world = load_mesh_points(mesh, mesh_points, scene_units=scene_units, seed=seed)
    # ``load_mesh_points`` has already converted scene units to metres.
    full_local, full_da3, keep = align_full_points_to_local(
        full_world,
        first_from_world,
        da3_scale,
        center,
        scale,
        scene_units=1.0,
        clip_bound=clip_bound,
        return_mask=True,
    )
    occupancy = voxelize_points(full_local, resolution=64, bound=clip_bound)
    support = downsample_support(occupancy, latent_resolution=16, mode="max")
    return {
        "partial_local": partial_local,
        "full_world": full_world,
        "full_da3": full_da3,
        "full_local": full_local,
        "full_keep": keep,
        "center_da3": center,
        "local_scale": scale,
        "occupancy": occupancy,
        "support": support,
    }


# Keep the descriptive alias aligned with the compatibility wrapper (which
# knows the formal composed-Y-up manifest convention).  The earlier binding
# near ``load_mesh_points`` is intentionally replaced here after the wrapper
# has been defined.
mesh_to_world_points = mesh_points_world


__all__ = [
    "EPS",
    "LocalFrame",
    "Y_UP_TO_Z_UP",
    "align_full_points_to_local",
    "align_full_to_partial_frame",
    "apply_transform",
    "bbox_center_to_da3",
    "da3_first_to_gt_first",
    "da3_first_to_world",
    "da3_over_gt_scale",
    "decode_predicted_center",
    "downsample_support",
    "estimate_da3_to_gt_scale",
    "first_points_to_view",
    "full_world_to_local",
    "gt_first_to_da3_first",
    "inverse_transform",
    "load_mesh_arrays",
    "load_mesh_points",
    "merge_partial_views",
    "mesh_to_world_points",
    "mesh_points_world",
    "normalize_partial",
    "normalize_partial_cloud",
    "normalize_partial_by_predicted_center",
    "occupancy_support",
    "partial_cloud_from_views",
    "points_to_occupancy",
    "prepare_object_geometry",
    "sample_mesh_surface",
    "support_grid",
    "transform_points",
    "unproject_depth",
    "unproject_masked_depth",
    "voxelize_64",
    "voxelize_points",
    "warp_points_to_da3_first",
    "warp_gt_points_to_da3",
    "world_points_to_first",
    "world_points_to_da3_first",
    "world_to_first",
]
