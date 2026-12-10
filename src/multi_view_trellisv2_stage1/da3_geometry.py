"""Compatibility imports for DA3 geometry, now implemented in common."""

from multi_view_trellisv2_common.da3_geometry import (
    CalibratedDA3Geometry,
    calibrate_depths,
)

__all__ = ["CalibratedDA3Geometry", "calibrate_depths"]
