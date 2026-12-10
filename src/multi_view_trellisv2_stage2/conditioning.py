"""Stage-2 re-exports of the shared multi-view conditioning contract."""

from multi_view_trellisv2_stage1.conditioning import (
    active_grid_coords,
    build_grid_evidence,
    crop_camera,
    crop_object_views,
    object_occupancies,
    object_visual_evidence,
    plucker_patch_rays,
    serialize_spatial_coords,
)
from multi_view_trellisv2_stage1.dino_grid import (
    GridFeatureAggregator,
    GridFeatureResult,
)

__all__ = [
    "GridFeatureAggregator", "GridFeatureResult", "active_grid_coords",
    "build_grid_evidence", "crop_camera", "crop_object_views",
    "object_occupancies", "object_visual_evidence", "plucker_patch_rays",
    "serialize_spatial_coords",
]
