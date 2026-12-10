"""Compatibility imports for GT geometry, now implemented in common."""

from multi_view_trellisv2_common.gt_geometry import (
    GEOMETRY_CONTRACT,
    GEOMETRY_SOURCE,
    NoisyGTGeometry,
    camera_z_depths,
)

__all__ = ["GEOMETRY_CONTRACT", "GEOMETRY_SOURCE", "NoisyGTGeometry", "camera_z_depths"]
