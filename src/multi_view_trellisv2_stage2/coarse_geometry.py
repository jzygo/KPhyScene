"""Stage1 local geometry retained by stage2 and stage3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from multi_view_trellisv2_stage1.geometry import normalize_partial_by_predicted_center
from pipeline.artifacts.coordinates import CoarseObjectFrame

from .coordinates import clip_mesh_to_cube, conservative_mesh_voxel_coords

STAGE1_LOCAL_FRAME_CONTRACT = "stage1_local_identity_v1"


@dataclass(frozen=True)
class CoarseGeometry:
    frame: CoarseObjectFrame
    source_coords: torch.Tensor
    source_resolution: int

    def object_occupancy(self, *, device: torch.device | str) -> torch.Tensor:
        """Return the original stage1 cells without resampling their coordinates."""
        size = self.source_resolution
        source = torch.zeros((1, 1, size, size, size), device=device)
        coords = self.source_coords.to(device=device, dtype=torch.long)
        source[0, 0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0
        return source


def attach_stage1_frame(obj: Any) -> Any:
    """Attach SLat/cache metadata without changing a prepared Stage1 object."""
    resolution = int(obj.full_voxel_resolution)
    frame = CoarseObjectFrame.from_stage1(
        predicted_center_da3=obj.predicted_center_da3,
        partial_scale_da3=obj.partial_scale,
        voxel_size=1.0 / resolution,
    )
    center = torch.as_tensor(frame.center_da3, dtype=torch.float64)
    obj.object_center_da3 = center
    obj.object_space_scale = frame.da3_to_object_scale
    obj.object_bounds_da3 = center + torch.tensor(
        [frame.lower_stage1_local, frame.upper_stage1_local], dtype=torch.float64
    ) * frame.stage1_partial_scale_da3
    obj.object_center_source = "dtt_predicted_center_stage1_local"
    obj.object_frame_contract = STAGE1_LOCAL_FRAME_CONTRACT
    obj.object_space_extent = frame.target_extent
    obj.stage1_center_da3 = obj.dtt_predicted_center_da3 = center.clone()
    obj.stage1_partial_scale = frame.stage1_partial_scale_da3
    obj.coarse_frame = frame
    obj.coarse_geometry = CoarseGeometry(frame, obj.full_voxel_coords, resolution)
    return obj


def build_coarse_geometry(
    vertices_da3: np.ndarray,
    faces: np.ndarray,
    partial_da3: Any,
    center_da3: Any,
    *,
    partial_bound: float,
    clip_bound: float,
    resolution: int,
    clip_epsilon: float,
) -> CoarseGeometry:
    """Rasterize GT triangles in the unchanged DTT-centred Stage1 cube."""
    if not np.isfinite(partial_bound) or not 0 < partial_bound <= clip_bound:
        raise ValueError("require 0 < local_partial_bound <= local_clip_bound")
    # Both the SS VAE and the pipeline bridge use the canonical unit cube.
    if float(clip_bound) != 0.5:
        raise ValueError("stage1-to-stage2 bridge requires local_clip_bound=0.5")
    if int(resolution) < 1:
        raise ValueError("voxel_resolution must be positive")
    if not np.isfinite(clip_epsilon) or not 0 <= clip_epsilon < clip_bound:
        raise ValueError("mesh_clip_epsilon must be in [0, local_clip_bound)")
    partial = torch.as_tensor(partial_da3, dtype=torch.float64).cpu()
    center = torch.as_tensor(center_da3, dtype=torch.float64).cpu().reshape(3)
    _, partial_scale = normalize_partial_by_predicted_center(
        partial, center, bound=float(partial_bound)
    )
    scale = float(partial_scale)
    vertices = (np.asarray(vertices_da3, dtype=np.float64) - center.numpy()) / scale
    vertices, clipped_faces = clip_mesh_to_cube(
        vertices, faces, bound=clip_bound, epsilon=clip_epsilon
    )
    coords = conservative_mesh_voxel_coords(
        vertices, clipped_faces, resolution=int(resolution), bound=clip_bound
    )
    coords = torch.as_tensor(coords, dtype=torch.int32)
    frame = CoarseObjectFrame.from_stage1(
        predicted_center_da3=center,
        partial_scale_da3=partial_scale,
        voxel_size=1.0 / int(resolution),
    )
    return CoarseGeometry(frame, coords, int(resolution))


__all__ = [
    "CoarseGeometry", "STAGE1_LOCAL_FRAME_CONTRACT", "attach_stage1_frame",
    "build_coarse_geometry",
]
