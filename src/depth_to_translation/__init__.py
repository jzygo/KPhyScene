"""Depth-to-translation training pipeline.

The package is deliberately self contained at its public boundary.  The
dataset reader uses the prepared-scene source already used by PCOS, while the
model and training entry point do not require PCOS checkpoints.
"""

from .config import DepthToTranslationConfig
from .data import (
    DepthTranslationDataset,
    SceneIndex,
    SceneSample,
    build_target_log_scale,
    filter_boundary_background_mask_ids,
)
from .model import ObjectTranslationTransformer
from .vecsetx import LocalVecSetXEncoder
from .vision import PointFeatureAggregator, transform_anchor_points_to_cameras

__all__ = [
    "DepthToTranslationConfig",
    "DepthTranslationDataset",
    "SceneIndex",
    "SceneSample",
    "build_target_log_scale",
    "filter_boundary_background_mask_ids",
    "ObjectTranslationTransformer",
    "LocalVecSetXEncoder",
    "PointFeatureAggregator",
    "transform_anchor_points_to_cameras",
]
