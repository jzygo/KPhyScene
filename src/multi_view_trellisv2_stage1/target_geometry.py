"""Complete-mesh surface targets, using the same rasterizer as stage2."""

from typing import Any

import torch


def mesh_target_coords(
    sample: Any, obj: Any, *, resolution: int = 64, bound: float = 0.5
) -> torch.Tensor:
    # Lazy imports keep dataset/conditioning importable without O-Voxel.
    # A stage1 PreparedObject has no coarse AABB frame: mesh_vertices_local
    # uses its predicted center and inverse partial scale, without reframing.
    from multi_view_trellisv2_stage2.coordinates import (
        clip_mesh_to_cube,
        conservative_mesh_voxel_coords,
        mesh_vertices_local,
    )

    vertices, faces, _ = mesh_vertices_local(sample, obj)
    vertices, faces = clip_mesh_to_cube(vertices, faces, bound=bound, epsilon=1e-5)
    coords = conservative_mesh_voxel_coords(
        vertices, faces, resolution=resolution, bound=bound
    )
    return torch.from_numpy(coords.copy()).to(torch.int32)
