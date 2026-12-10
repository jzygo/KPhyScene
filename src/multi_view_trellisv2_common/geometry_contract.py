"""Shared invertible geometry gauge for stage1 targets and world export."""
from __future__ import annotations

import numpy as np

GEOMETRY_REBASE_CONTRACT = "largest_mask_view_affine_v1"
CLEAN_GT_GEOMETRY_SOURCES = frozenset({"noisy_gt", "calibrated_da3", "da3_uncalibrated"})


def geometry_view_index(masks, mask_id: int) -> int:
    """Select the same object view for forward and inverse geometry maps.

    Ties use the first selected view. Missing masks in legacy diagnostics
    use view zero; production samples retain their selected instance masks.
    """
    if masks is None:
        return 0
    values = np.asarray(masks)
    if values.ndim != 3 or len(values) == 0:
        raise ValueError("selected masks must have shape [V,H,W]")
    areas = (values == int(mask_id)).sum(axis=(1, 2))
    if not areas.any():
        raise ValueError(f"object {mask_id} is absent from every selected view")
    return int(np.argmax(areas))
