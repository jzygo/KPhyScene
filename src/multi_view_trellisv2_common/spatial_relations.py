"""Signed AABB face gaps and distance-rank sampling utilities."""
from __future__ import annotations

import numpy as np


def minimum_signed_face_gap(a, b):
    """min_axis max(a_min-b_max, b_min-a_max), in the boxes' length units.

    This is the requested minimum face gap, NOT Euclidean separation. An
    overlapping axis has a negative gap and negatives deliberately rank first,
    even when another axis is far apart. Do not clamp or take absolute values.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (a.shape != (2, 3) or b.shape != (2, 3) or not np.isfinite([a, b]).all()
            or np.any(a[0] > a[1]) or np.any(b[0] > b[1])):
        raise ValueError("expected finite AABBs shaped [2,3] with min <= max")
    return float(np.maximum(a[0]-b[1], b[0]-a[1]).min())


def linear_distance_rank_probabilities(distances, rng=None):
    """Nearest to farthest gets exactly N,...,1, even for equal distances.

    Ties use a reproducible random order when an RNG is supplied, otherwise a
    stable input order. No distance-dependent scale or clipping is introduced.
    """
    values = np.asarray(distances, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("distances must be a nonempty finite vector")
    order = (np.lexsort((rng.random(len(values)), values)) if rng is not None
             else np.argsort(values, kind="stable"))
    weights = np.empty(len(values), dtype=float)
    weights[order] = np.arange(len(values), 0, -1)
    return weights / weights.sum()
