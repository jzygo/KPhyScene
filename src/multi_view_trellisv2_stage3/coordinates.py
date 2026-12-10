"""UV-preserving PBR conversion in the shared shape/texture object frame."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np

from .materials import material_groups, canonicalize_base_color
from multi_view_trellisv2_common.material_contract import (
    SOURCE_PBR_POLICY, recorded_material_policy, semantic_pbr_values,
)

from multi_view_trellisv2_stage1.geometry import Y_UP_TO_Z_UP, transform_points
from multi_view_trellisv2_stage2.coordinates import (
    _mesh_path,
    _needs_axis_conversion,
    _world_to_da3_first,
    object_space_frame,
)


def _clip_triangle_with_uv(
    triangle: np.ndarray,
    uv: np.ndarray,
    *,
    bound: float,
    epsilon: float,
) -> list[np.ndarray]:
    """Sutherland-Hodgman clipping while interpolating UVs."""

    polygon = [np.concatenate((triangle[i], uv[i])) for i in range(3)]
    low, high = -float(bound) + float(epsilon), float(bound) - float(epsilon)
    for axis in range(3):
        for threshold, greater in ((low, True), (high, False)):
            if not polygon:
                break
            clipped: list[np.ndarray] = []
            previous = polygon[-1]
            previous_inside = bool(previous[axis] >= threshold) if greater else bool(previous[axis] <= threshold)
            for current in polygon:
                current_inside = bool(current[axis] >= threshold) if greater else bool(current[axis] <= threshold)
                if current_inside != previous_inside:
                    denominator = float(current[axis] - previous[axis])
                    ratio = 0.0 if abs(denominator) < 1.0e-15 else (
                        threshold - float(previous[axis])
                    ) / denominator
                    clipped.append(previous + np.clip(ratio, 0.0, 1.0) * (current - previous))
                if current_inside:
                    clipped.append(current)
                previous, previous_inside = current, current_inside
            polygon = clipped
    return polygon


def _render_material_policy(sample: Any) -> bool:
    """Only replay material edits recorded by the RGB manifest."""
    if sample.scene.get("material_recovery"):
        return False  # Recovered GLBs already define both RGB and target materials.
    return recorded_material_policy(sample.scene) != SOURCE_PBR_POLICY


def _match_render_material(material: Any, category: str) -> None:
    """Use the same scalar PBR recipe as the Blender RGB renderer."""
    linked = material.metallicRoughnessTexture is not None
    rough, metal = semantic_pbr_values(
        category,
        1.0 if material.roughnessFactor is None else float(material.roughnessFactor),
        1.0 if material.metallicFactor is None else float(material.metallicFactor),
        roughness_linked=linked, metallic_linked=linked,
    )
    material.roughnessFactor, material.metallicFactor = rough, metal


def _pbr_visual(geometry: Any, uv: np.ndarray):
    from PIL import Image
    import trimesh

    material = getattr(getattr(geometry, "visual", None), "material", None)
    material = copy.deepcopy(material)
    if material is not None and not isinstance(material, trimesh.visual.material.PBRMaterial):
        material = material.to_pbr() if hasattr(material, "to_pbr") else None
    if material is None:
        color = np.asarray(
            getattr(getattr(geometry, "visual", None), "main_color", [204, 204, 204, 255]),
            dtype=np.uint8,
        ).reshape(-1)[:4]
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=color, metallicFactor=0.0, roughnessFactor=1.0
        )
    canonicalize_base_color(material)
    # O-Voxel's native texture sampler requires every map to be square with a
    # power-of-two edge.  Real GLBs do not guarantee either property (for
    # example ScanNet contains 400x400 and 200x61 maps).  UVs are normalized,
    # so resizing in texture space preserves their mapping while satisfying
    # the converter contract.  Normalize all maps, not only base color: the
    # same native check also covers metallic/roughness, emissive, and normal.
    resampling = getattr(Image, "Resampling", Image)
    for name in (
        "baseColorTexture",
        "metallicRoughnessTexture",
        "emissiveTexture",
        "normalTexture",
    ):
        image = getattr(material, name, None)
        if image is None:
            continue
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid {name} size: {image.size}")
        if width != height or width & (width - 1):
            side = 1 << int(math.ceil(math.log2(max(width, height))))
            image = image.resize((side, side), resample=resampling.LANCZOS)
        setattr(material, name, image)
    return trimesh.visual.TextureVisuals(uv=uv, material=material)


def _clip_geometry(
    geometry: Any, vertices: np.ndarray, *, bound: float, epsilon: float,
    render_category: str | None = None,
):
    """Clip one material group without losing texture interpolation."""

    import trimesh

    faces = np.asarray(geometry.faces, dtype=np.int64)
    source_uv = getattr(getattr(geometry, "visual", None), "uv", None)
    uv = (
        np.asarray(source_uv, dtype=np.float64)
        if source_uv is not None and len(source_uv) == len(vertices)
        else np.zeros((len(vertices), 2), dtype=np.float64)
    )
    low, high = -float(bound) + float(epsilon), float(bound) - float(epsilon)
    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    overlap = np.isfinite(triangles).all(axis=(1, 2))
    overlap &= (triangles.max(axis=1) >= low).all(axis=1)
    overlap &= (triangles.min(axis=1) <= high).all(axis=1)
    triangles, triangle_uv = triangles[overlap], uv[faces[overlap]]
    if not len(triangles):
        return None
    contained = ((triangles >= low) & (triangles <= high)).all(axis=(1, 2))
    if contained.all():
        # Match the original face order and duplicated vertices/UV seams.
        values = triangles.reshape(-1, 3)
        texture_uv = triangle_uv.reshape(-1, 2)
        indices = np.arange(len(values), dtype=np.int64).reshape(-1, 3)
    else:
        out_vertices: list[np.ndarray] = []
        out_uv: list[np.ndarray] = []
        out_faces: list[tuple[int, int, int]] = []
        for triangle, face_uv, inside in zip(triangles, triangle_uv, contained):
            if inside:
                polygon = np.concatenate((triangle, face_uv), axis=1)
            else:
                polygon = _clip_triangle_with_uv(
                    triangle, face_uv, bound=bound, epsilon=epsilon
                )
            if len(polygon) < 3:
                continue
            start = len(out_vertices)
            out_vertices.extend(point[:3] for point in polygon)
            out_uv.extend(point[3:] for point in polygon)
            out_faces.extend(
                (start, start + index, start + index + 1)
                for index in range(1, len(polygon) - 1)
            )
        if not out_faces:
            return None
        values = np.asarray(out_vertices, dtype=np.float64)
        texture_uv = np.asarray(out_uv, dtype=np.float64)
        indices = np.asarray(out_faces, dtype=np.int64)
    triangles = values[indices]
    area2 = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    indices = indices[np.isfinite(area2) & (area2 > 1.0e-12)]
    if not len(indices):
        return None
    visual = _pbr_visual(geometry, texture_uv)
    if render_category is not None:
        _match_render_material(visual.material, render_category)
    return trimesh.Trimesh(
        vertices=np.clip(values, -bound + epsilon, bound - epsilon),
        faces=indices,
        visual=visual,
        process=False,
        validate=False,
    )


def local_textured_scene(
    sample: Any,
    obj: Any,
    *,
    epsilon: float = 1.0e-5,
):
    """Flatten GLB nodes once and map geometry/materials to stage2 object space.

    Stage3 uses dataset world metres and a complete-mesh AABB frame. UVs remain
    tied to triangles. The shared clipping helper also supports legacy callers.
    """

    import trimesh

    record = dict(obj.record)
    path = _mesh_path(record, sample.scene.get("_dtt_root"))
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        loaded = trimesh.Scene(loaded)
    if not isinstance(loaded, trimesh.Scene):
        raise TypeError(f"unsupported textured mesh payload: {type(loaded).__name__}")

    pose = record.get("world_from_canonical_model_dataset_z_up")
    if pose is None:
        pose = record.get("world_from_model")
    coordinate_system = str(
        sample.scene.get("coordinate_system")
        or (sample.scene.get("scene", {}) or {}).get("coordinate_system")
        or ""
    )
    world_from_model = None
    if pose is not None:
        world_from_model = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        source_subset = str(sample.scene.get("subset") or sample.subset)
        if _needs_axis_conversion(
            record, subset=source_subset, coordinate_system=coordinate_system
        ):
            world_from_model = np.asarray(Y_UP_TO_Z_UP) @ world_from_model
    units = float(sample.metadata.get("scene_units_in_meters", 1.0))
    if not np.isfinite(units) or units <= 0:
        raise ValueError(f"invalid scene unit scale: {units}")
    frame = object_space_frame(sample, obj)

    output = trimesh.Scene()
    render_category = str(record.get("category", "unknown")) if _render_material_policy(sample) else None
    nodes = list(loaded.graph.nodes_geometry)
    entries = [
        (node_name, *loaded.graph[node_name]) for node_name in nodes
    ] or [
        (name, np.eye(4), name) for name in loaded.geometry
    ]
    for index, (_, node_from_geometry, geometry_name) in enumerate(entries):
        geometry = loaded.geometry.get(geometry_name)
        if not isinstance(geometry, trimesh.Trimesh) or not len(geometry.faces):
            continue
        linear_colors = record.get("model", {}).get("vertex_color_space") == "linear"
        for group_index, geometry in enumerate(material_groups(geometry, vertex_colors_linear=linear_colors)):
            vertices = np.asarray(
                transform_points(np.asarray(geometry.vertices), node_from_geometry),
                dtype=np.float64,
            )
            if world_from_model is not None:
                vertices = np.asarray(transform_points(vertices, world_from_model))
            vertices *= units
            vertices = _world_to_da3_first(sample, obj, vertices)
            vertices = (vertices - frame.center_da3[None]) * frame.normalization_scale
            clipped = _clip_geometry(
                geometry,
                vertices,
                bound=0.5,
                epsilon=float(epsilon),
                render_category=render_category,
            )
            if clipped is not None:
                name = f"material_{index:05d}_{group_index:05d}"
                output.add_geometry(clipped, geom_name=name, node_name=name)
    if not output.geometry:
        raise ValueError(f"textured mesh has no triangles inside the object cube: {path}")
    return output, Path(path)


__all__ = ["local_textured_scene"]
