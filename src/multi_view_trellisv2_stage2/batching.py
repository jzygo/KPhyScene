"""Assemble cached shape targets and shared multi-view evidence."""

from __future__ import annotations

import torch

from .conditioning import build_grid_evidence, object_visual_evidence
from .model import PartialGeometryStage2, RawStage2Batch
from .shape_cache import ShapeLatentRecord


def build_raw_stage2_batch(
    model: PartialGeometryStage2,
    obj,
    target: ShapeLatentRecord,
    *,
    device: torch.device | str,
) -> RawStage2Batch:
    grid, visible = build_grid_evidence(
        obj,
        grid_size=int(model.config.model.grid_size),
        feature_dim=int(model.config.model.dino_feature_dim),
        device=device,
    )
    visual_features, visual_cameras = object_visual_evidence(obj, device=device)
    return RawStage2Batch(
        target_coords=target.coords.to(device),
        target_feats=target.feats.to(device),
        view_features=grid,
        visible=visible,
        visual_features=visual_features,
        visual_cameras=visual_cameras,
    )


__all__ = ["build_raw_stage2_batch"]
