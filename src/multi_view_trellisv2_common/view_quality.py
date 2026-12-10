"""Object-aware quality scoring for the first stage-1 camera anchor.

Legacy comparison helper. Production selection uses view_selection.py.

The score is intentionally aligned with
``dataset/prepare_origin_datasets_new/assess_multiview_scene_quality.py``:
it rewards objects that are both detailed in absolute pixels and substantial
relative to their best available view, then penalises small visible instances,
truncation, background-dominant framing, and depth-supported occlusion.

Only the anchor camera is quality sampled.  Stage-1's existing co-visibility
selector remains responsible for all companion views.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


FORMAL_RESOLUTION = 512
MIN_OBJECT_PIXELS_512 = 1024
DETAIL_PIXELS_512 = 2621
MIN_RELATIVE_OBJECT_AREA = 0.25
MIN_FOREGROUND_FRACTION = 0.20
MIN_WELL_OBSERVED_FRACTION = 0.50
MAX_SMALL_VISIBLE_OBJECT_FRACTION = 0.50
MAX_RELATIVE_VISIBILITY_LOSS = 0.60
SEVERE_OCCLUSION_PROXY = 0.55
MAX_BOUNDARY_OBJECT_FRACTION = 0.50
GROUP_SIZE = 4


@dataclass(frozen=True)
class _FrameMeasurement:
    counts: dict[int, int]
    visible_ids: frozenset[int]
    boundary_ids: frozenset[int]
    border_counts: dict[int, int]
    touching_counts: dict[int, int]
    depth_behind_counts: dict[int, int]
    foreground_pixels: int
    center_foreground_fraction: float
    width: int
    height: int
    has_depth: bool


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, value)))


def _add_counts(destination: dict[int, int], ids: np.ndarray, counts: np.ndarray) -> None:
    for instance_id, count in zip(ids.tolist(), counts.tolist()):
        key = int(instance_id)
        if key:
            destination[key] = destination.get(key, 0) + int(count)


def _measure_frame(
    source: Any,
    frame: dict[str, Any],
    foreground_ids: frozenset[int],
) -> _FrameMeasurement:
    """Read one frame and collect the assessor's mask/depth observables."""

    mask = np.asarray(source.load_instance_id(frame))
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Instance-ID image must be a non-empty 2D array")
    if not np.issubdtype(mask.dtype, np.integer) or int(mask.min()) < 0:
        raise ValueError("Instance-ID image must contain non-negative integers")
    mask = np.asarray(mask, dtype=np.int64)
    active = np.isin(mask, tuple(foreground_ids))
    values, value_counts = np.unique(mask[active], return_counts=True)
    counts: dict[int, int] = {}
    _add_counts(counts, values, value_counts)

    border = np.zeros(mask.shape, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    border_values, border_value_counts = np.unique(
        mask[border & active], return_counts=True
    )
    boundary_ids: set[int] = set()
    border_counts: dict[int, int] = {}
    for instance_id, count in zip(
        border_values.tolist(), border_value_counts.tolist()
    ):
        key = int(instance_id)
        if key and int(count) > 0:
            boundary_ids.add(key)
            border_counts[key] = int(count)

    depth: np.ndarray | None = None
    if "metric_depth" in frame:
        candidate = np.asarray(source.load_metric_depth(frame), dtype=np.float64)
        if candidate.shape != mask.shape:
            raise ValueError(
                f"Metric depth/instance-ID shape mismatch: {candidate.shape} vs {mask.shape}"
            )
        candidate[~np.isfinite(candidate)] = 0.0
        candidate[candidate <= 0.0] = 0.0
        depth = candidate

    touching: dict[int, int] = {}
    behind: dict[int, int] = {}
    pairs = (
        (mask[:-1, :], mask[1:, :], active[:-1, :], active[1:, :]),
        (mask[:, :-1], mask[:, 1:], active[:, :-1], active[:, 1:]),
    )
    depth_pairs = (
        (depth[:-1, :], depth[1:, :]) if depth is not None else None,
        (depth[:, :-1], depth[:, 1:]) if depth is not None else None,
    )
    for (left, right, left_active, right_active), depth_pair in zip(
        pairs, depth_pairs
    ):
        different = left_active & right_active & (left != right)
        if not different.any():
            continue
        left_ids, left_counts = np.unique(left[different], return_counts=True)
        right_ids, right_counts = np.unique(right[different], return_counts=True)
        _add_counts(touching, left_ids, left_counts)
        _add_counts(touching, right_ids, right_counts)
        if depth_pair is None:
            continue
        left_depth, right_depth = depth_pair
        valid = different & (left_depth > 0.0) & (right_depth > 0.0)
        if not valid.any():
            continue
        tolerance = np.maximum(1e-5, np.minimum(left_depth, right_depth) * 0.01)
        left_behind = valid & (left_depth > right_depth + tolerance)
        right_behind = valid & (right_depth > left_depth + tolerance)
        ids, edge_counts = np.unique(left[left_behind], return_counts=True)
        _add_counts(behind, ids, edge_counts)
        ids, edge_counts = np.unique(right[right_behind], return_counts=True)
        _add_counts(behind, ids, edge_counts)

    radius = max(1, min(mask.shape) * 3 // 32)
    center = active[
        mask.shape[0] // 2 - radius : mask.shape[0] // 2 + radius,
        mask.shape[1] // 2 - radius : mask.shape[1] // 2 + radius,
    ]
    return _FrameMeasurement(
        counts=counts,
        visible_ids=frozenset(counts),
        boundary_ids=frozenset(boundary_ids),
        border_counts=border_counts,
        touching_counts=touching,
        depth_behind_counts=behind,
        foreground_pixels=int(active.sum()),
        center_foreground_fraction=float(center.mean()) if center.size else 0.0,
        width=int(mask.shape[1]),
        height=int(mask.shape[0]),
        has_depth=depth is not None,
    )


def _resolved_workers(configured: int, frame_count: int) -> int:
    if frame_count < 2:
        return 1
    if configured > 0:
        return min(int(configured), frame_count)
    # Camera products are independent files.  Bound I/O concurrency rather
    # than starting one thread for every possible frame in every DataLoader
    # worker.
    return min(8, frame_count)


def score_camera_views(
    source: Any,
    frames: Sequence[dict[str, Any]],
    foreground_ids: Iterable[int],
    *,
    workers: int,
) -> list[float]:
    """Return one quality score per frame, measuring all views in parallel.

    Formal stage-1 scenes contain 64 views, so this reads their masks/depths
    concurrently before calculating cross-view maxima.  The return order is
    exactly the input frame order.
    """

    if not frames:
        raise ValueError("Cannot score an empty camera list")
    foreground = frozenset(int(value) for value in foreground_ids if int(value) > 0)
    if not foreground:
        # A scene may contain only background entries in its object registry.
        # Keep it loadable, but make every camera ineligible for quality-based
        # anchor sampling.
        return [0.0] * len(frames)
    worker_count = _resolved_workers(workers, len(frames))
    if worker_count == 1:
        measurements = [_measure_frame(source, frame, foreground) for frame in frames]
    else:
        with ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="camera-quality"
        ) as executor:
            measurements = list(
                executor.map(
                    lambda frame: _measure_frame(source, frame, foreground), frames
                )
            )

    pixel_count = measurements[0].width * measurements[0].height
    if any(
        measurement.width * measurement.height != pixel_count
        for measurement in measurements
    ):
        raise ValueError("Camera-quality scoring requires consistent view resolutions")
    min_pixels = max(
        1,
        int(round(MIN_OBJECT_PIXELS_512 * pixel_count / (FORMAL_RESOLUTION**2))),
    )
    detail_pixels = max(
        1,
        int(round(DETAIL_PIXELS_512 * pixel_count / (FORMAL_RESOLUTION**2))),
    )
    max_counts = {
        mask_id: max(
            (measurement.counts.get(mask_id, 0) for measurement in measurements),
            default=0,
        )
        for mask_id in foreground
    }
    eligible_ids = {
        mask_id for mask_id, maximum in max_counts.items() if maximum >= min_pixels
    }
    reconstructable_ids = {
        mask_id
        for mask_id, maximum in max_counts.items()
        if maximum >= detail_pixels
    }

    scores: list[float] = []
    for measurement in measurements:
        counts = measurement.counts
        visible_reconstructable = measurement.visible_ids & reconstructable_ids
        relative_area = {
            mask_id: counts[mask_id] / max_counts[mask_id]
            for mask_id in visible_reconstructable
        }
        well_observed = {
            mask_id
            for mask_id in visible_reconstructable
            if counts[mask_id] >= detail_pixels
            and relative_area[mask_id] >= MIN_RELATIVE_OBJECT_AREA
        }
        small_visible = {
            mask_id
            for mask_id in measurement.visible_ids
            if counts[mask_id] < detail_pixels
        }
        useful_ids = {
            mask_id
            for mask_id in eligible_ids
            if counts.get(mask_id, 0) >= min_pixels
        }
        detail_ids = {
            mask_id
            for mask_id in eligible_ids
            if counts.get(mask_id, 0) >= detail_pixels
        }
        visibility_loss = (
            1.0 - float(np.mean(list(relative_area.values())))
            if relative_area
            else 1.0
        )
        crowd_pixels = sum(
            measurement.touching_counts.get(mask_id, 0) for mask_id in useful_ids
        )
        behind_pixels = sum(
            measurement.depth_behind_counts.get(mask_id, 0) for mask_id in useful_ids
        )
        useful_pixels = sum(counts.get(mask_id, 0) for mask_id in useful_ids)
        crowd_component = _clip(crowd_pixels / max(1, useful_pixels) / 0.15)
        depth_component = _clip(behind_pixels / max(1, useful_pixels) / 0.08)
        if measurement.has_depth:
            occlusion_proxy = _clip(
                0.72 * visibility_loss
                + 0.20 * depth_component
                + 0.08 * crowd_component
            )
        else:
            occlusion_proxy = _clip(0.84 * visibility_loss + 0.16 * crowd_component)
        boundary_rate = len(
            visible_reconstructable & measurement.boundary_ids
        ) / max(1, len(visible_reconstructable))
        border_foreground_fraction = sum(
            measurement.border_counts.get(mask_id, 0)
            for mask_id in visible_reconstructable
        ) / max(1, 2 * (measurement.width + measurement.height) - 4)
        well_observed_fraction = len(well_observed) / max(
            1, len(visible_reconstructable)
        )
        local_detail_fraction = len(
            detail_ids & visible_reconstructable
        ) / max(1, len(visible_reconstructable))
        small_visible_fraction = len(small_visible) / max(1, len(measurement.visible_ids))
        foreground_fraction = measurement.foreground_pixels / max(
            1, measurement.width * measurement.height
        )
        foreground_score = _clip(foreground_fraction / MIN_FOREGROUND_FRACTION)
        inclusion_score = _clip(
            well_observed_fraction * (0.70 + 0.30 * local_detail_fraction)
        )
        truncation_proxy = _clip(
            0.65 * boundary_rate
            + 0.35 * _clip(border_foreground_fraction / 0.35)
        )
        segmentation_score = _clip(
            1.0 - 0.72 * truncation_proxy - 0.28 * crowd_component
        )
        center_score = _clip(measurement.center_foreground_fraction / 0.10)
        score = 100.0 * (
            0.52 * inclusion_score
            + 0.30 * (1.0 - occlusion_proxy)
            + 0.14 * segmentation_score
            + 0.04 * center_score
        )
        score *= 0.35 + 0.65 * well_observed_fraction
        score *= 1.0 - 0.50 * small_visible_fraction
        score *= foreground_score
        failed_quality_gate = any(
            (
                foreground_fraction < MIN_FOREGROUND_FRACTION,
                not visible_reconstructable,
                well_observed_fraction < MIN_WELL_OBSERVED_FRACTION,
                small_visible_fraction > MAX_SMALL_VISIBLE_OBJECT_FRACTION,
                visibility_loss >= MAX_RELATIVE_VISIBILITY_LOSS,
                boundary_rate > MAX_BOUNDARY_OBJECT_FRACTION,
            )
        )
        # Keep the anchor distribution aligned with the auditor: a rejected
        # view cannot remain near the top merely because one neighbouring
        # object is large, and severe occlusion is stricter still.
        if failed_quality_gate:
            score = min(score, 40.0)
        if occlusion_proxy >= SEVERE_OCCLUSION_PROXY:
            score = min(score, 35.0)
        scores.append(float(score))
    return scores


def sample_quality_anchor(
    scores: Sequence[float], rng: random.Random,
) -> int:
    """Sample an anchor from the quality-ranked top half of the cameras.

    For the formal 64-view contract this creates eight four-view groups.  The
    group probabilities are exactly ``8/36, 7/36, ..., 1/36``; the selected
    group is sampled uniformly internally.  Generic smaller test scenes use
    the same descending-group rule, with a final short group when needed.
    """

    if not scores:
        raise ValueError("Cannot sample an anchor from no camera scores")
    ranked = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
    top_count = max(1, len(ranked) // 2)
    top_half = ranked[:top_count]
    groups = [
        top_half[offset : offset + GROUP_SIZE]
        for offset in range(0, len(top_half), GROUP_SIZE)
    ]
    weights = list(range(len(groups), 0, -1))
    group = rng.choices(groups, weights=weights, k=1)[0]
    return int(rng.choice(group))


__all__ = ["sample_quality_anchor", "score_camera_views"]
