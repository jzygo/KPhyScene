"""Assemble cached shape/PBR targets and image evidence."""

from __future__ import annotations

import torch

from multi_view_trellisv2_stage1.conditioning import object_visual_evidence

from .model import PartialGeometryStage3, RawStage3Batch
from .targets import TextureLatentRecord


def build_raw_stage3_batch(
    model: PartialGeometryStage3,
    obj,
    target: TextureLatentRecord,
    *,
    device: torch.device | str,
) -> RawStage3Batch:
    visual_features, visual_cameras = object_visual_evidence(obj, device=device)
    return RawStage3Batch(
        target_coords=target.coords.to(device),
        shape_feats=target.shape_feats.to(device),
        texture_feats=target.texture_feats.to(device),
        visual_features=visual_features,
        visual_cameras=visual_cameras,
    )


__all__ = ["build_raw_stage3_batch"]
