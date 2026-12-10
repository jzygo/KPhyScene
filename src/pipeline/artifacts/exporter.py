"""Mesh/PBR export without the optional CuMesh post-processing dependency."""

from __future__ import annotations

import colorsys
import math
from typing import Any

import numpy as np


def _nearest_face_attributes(
    vertices: np.ndarray,
    faces: np.ndarray,
    voxel_coords: np.ndarray,
    voxel_attrs: np.ndarray,
    *,
    resolution: int,
) -> np.ndarray:
    """Sample decoded PBR values at triangle centroids."""

    from scipy.spatial import cKDTree

    if len(voxel_coords) == 0:
        raise ValueError("decoded PBR volume is empty")
    centres = (voxel_coords.astype(np.float32) + 0.5) / float(resolution) - 0.5
    face_centres = vertices[faces].mean(axis=1)
    tree = cKDTree(centres)
    _, indices = tree.query(face_centres, k=1, workers=-1)
    return np.clip(voxel_attrs[np.asarray(indices, dtype=np.int64)], 0.0, 1.0)


def _atlas_visual(
    mesh: Any,
    face_attrs: np.ndarray,
    *,
    texture_size: int,
):
    """Build a deterministic one-cell-per-face PBR atlas.

    Each triangle receives a constant decoded PBR value. Geometry vertices are
    duplicated so every face owns its UVs; this preserves material boundaries
    and produces a standard self-contained glTF PBR material.
    """

    from PIL import Image
    import trimesh

    face_count = len(mesh.faces)
    face_attrs = np.clip(np.asarray(face_attrs, dtype=np.float32), 0.0, 1.0).copy()
    # VAE reconstruction noise around alpha=1 is not meaningful transparency.
    # Keep genuinely translucent faces, but do not put opaque objects through
    # the renderer's sorted alpha-blending path for errors below two percent.
    face_attrs[face_attrs[:, 5] >= 0.98, 5] = 1.0
    cells = int(math.ceil(math.sqrt(face_count)))
    cell_size = max(1, int(texture_size) // max(cells, 1))
    size = max(1, cells * cell_size)
    # Fill one texel per face, then expand tiles in C. The old Python loop
    # performed several allocations for every triangle (up to 100k/object).
    base_cells = np.zeros((cells * cells, 4), dtype=np.uint8)
    mr_cells = np.zeros((cells * cells, 3), dtype=np.uint8)
    base_cells[:face_count] = np.rint(face_attrs[:, [0, 1, 2, 5]] * 255.0).astype(np.uint8)
    # Match Python round(float(attr) * 255), including half-to-even rounding.
    mr_cells[:face_count, 1:3] = np.rint(
        face_attrs[:, [4, 3]].astype(np.float64) * 255.0
    ).astype(np.uint8)
    base = base_cells.reshape(cells, cells, 4).repeat(cell_size, 0).repeat(cell_size, 1)
    mr = mr_cells.reshape(cells, cells, 3).repeat(cell_size, 0).repeat(cell_size, 1)
    duplicated = np.asarray(mesh.vertices, dtype=np.float32)[mesh.faces].reshape(-1, 3)
    new_faces = np.arange(face_count * 3, dtype=np.int64).reshape(-1, 3)
    row, column = np.divmod(np.arange(face_count), cells)
    # All corners sample exactly the same texel centre; retain atlas filtering.
    uv = np.column_stack((
        (column * cell_size + cell_size // 2 + 0.5) / size,
        1.0 - (row * cell_size + cell_size // 2 + 0.5) / size,
    )).astype(np.float32).repeat(3, axis=0)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(base),
        metallicRoughnessTexture=Image.fromarray(mr),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="BLEND" if bool((face_attrs[:, 5] < 1.0).any()) else "OPAQUE",
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return trimesh.Trimesh(
        vertices=duplicated,
        faces=new_faces,
        # UV seams must not become normal seams on glossy inferred materials.
        vertex_normals=np.asarray(mesh.vertex_normals)[mesh.faces].reshape(-1, 3),
        visual=visual,
        process=False,
    )


def debug_material_color(object_id: int) -> tuple[float, float, float, float]:
    """Return a stable, distinct base color for a debug object.

    Golden-ratio hue spacing avoids depending on object ordering, so the same
    mask ID keeps its color across reruns while nearby objects are easy to
    distinguish.  Material response remains identical for every object.
    """

    hue = (int(object_id) * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 0.78)
    return float(red), float(green), float(blue), 1.0


def _neutral_material_visual(
    mesh: Any,
    *,
    base_color: tuple[float, float, float, float] | None = None,
):
    """Attach one neutral, opaque PBR material to the complete mesh.

    This deliberately avoids vertex colors and textures.  A medium gray,
    non-metallic, fairly rough material gives the renderer enough shading to
    reveal surface shape while keeping learned appearance out of the image.
    """

    import trimesh

    color = np.asarray(
        (
            base_color
            if base_color is not None
            else (166 / 255, 166 / 255, 166 / 255, 1.0)
        ),
        dtype=np.float32,
    )
    if color.shape != (4,) or not np.isfinite(color).all():
        raise ValueError("debug material base_color must be four finite values")
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=np.rint(
            np.clip(color, 0.0, 1.0) * 255.0
        ).astype(np.uint8),
        metallicFactor=0.0,
        roughnessFactor=0.8,
        alphaMode="OPAQUE",
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(material=material)
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32).copy(),
        faces=np.asarray(mesh.faces, dtype=np.int64).copy(),
        visual=visual,
        process=False,
    )


def pbr_mesh_scene(
    vertices: Any,
    faces: Any,
    voxel_coords: Any,
    voxel_attrs: Any,
    *,
    resolution: int,
    decimation_target: int,
    texture_size: int,
    neutral_material: bool = False,
    neutral_material_color: tuple[float, float, float, float] | None = None,
):
    """Create a trimesh.Scene from decoded shape and optional PBR voxels.

    ``neutral_material`` is the geometry-debug path.  It does not inspect the
    PBR voxel arrays and exports one fixed matte material instead.
    """

    import trimesh

    vertices_np = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    faces_np = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    coords_np = np.asarray(voxel_coords, dtype=np.int32).reshape(-1, 3)
    attrs_np = np.asarray(voxel_attrs, dtype=np.float32).reshape(-1, 6)
    if len(vertices_np) == 0 or len(faces_np) == 0:
        raise ValueError("decoded shape mesh is empty")
    raw = trimesh.Trimesh(vertices=vertices_np, faces=faces_np, process=False)
    # Four atlas pixels per face is a practical minimum for stable bilinear
    # sampling. Respect both the requested geometry budget and atlas capacity.
    face_limit = int(decimation_target)
    if not neutral_material:
        atlas_capacity = max(1, (int(texture_size) // 2) ** 2)
        face_limit = min(face_limit, atlas_capacity)
    if len(raw.faces) > face_limit:
        raw = raw.simplify_quadric_decimation(face_count=face_limit)
    if neutral_material:
        return trimesh.Scene(
            _neutral_material_visual(raw, base_color=neutral_material_color)
        )
    attrs = _nearest_face_attributes(
        np.asarray(raw.vertices), np.asarray(raw.faces), coords_np, attrs_np,
        resolution=int(resolution),
    )
    textured = _atlas_visual(raw, attrs, texture_size=int(texture_size))
    return trimesh.Scene(textured)


def add_scene(target: Any, source: Any, *, prefix: str) -> None:
    """Copy all geometries/nodes from one trimesh scene into another."""

    import trimesh

    if isinstance(source, trimesh.Trimesh):
        source = trimesh.Scene(source)
    for ordinal, node in enumerate(source.graph.nodes_geometry):
        transform, geometry_name = source.graph[node]
        target.add_geometry(
            source.geometry[geometry_name].copy(),
            node_name=f"{prefix}_{ordinal:04d}",
            geom_name=f"{prefix}_{ordinal:04d}",
            transform=np.asarray(transform, dtype=np.float64),
        )


__all__ = ["add_scene", "debug_material_color", "pbr_mesh_scene"]
