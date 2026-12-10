"""Object-first view selection from real instance masks, without neural models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

MASK_STATS_VERSION = 1


def component_mask(mask: np.ndarray, relative_area: float) -> np.ndarray:
    """Remove disconnected specks relative to this mask's largest component.

    No image-resolution area cutoff is used here: a genuinely small connected
    object remains intact. The view selector separately applies its low floor.
    """
    value = np.asarray(mask, dtype=bool)
    labels, count = ndimage.label(value, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return value.copy()
    areas = np.bincount(labels.ravel())
    threshold = max(1, int(math.ceil(float(areas[1:].max()) * float(relative_area))))
    keep = areas >= threshold
    keep[0] = False
    return keep[labels]


def frame_path(scene: Mapping[str, Any], frame: Mapping[str, Any], component: str) -> Path:
    path = Path(str(frame[component]["path"])).expanduser()
    return path if path.is_absolute() else Path(scene.get("_dtt_root", ".")) / path


class MaskStatsCache:
    """Compute per-scene mask summaries online without cache reads or writes."""

    def __init__(self, cache_dir: str | Path, *, component_relative_area: float = .02):
        self.root = Path(cache_dir)
        self.relative_area = float(component_relative_area)
        if not 0 <= self.relative_area <= 1:
            raise ValueError("component_relative_area must lie in [0, 1]")

    def get(self, scene: Mapping[str, Any]) -> dict[str, Any]:
        frames = list(scene["frames"])
        payload = dict(version=MASK_STATS_VERSION, frames={})
        for frame in frames:
            with Image.open(frame_path(scene, frame, "instance_id")) as image:
                ids = np.asarray(image)
            if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
                raise ValueError("instance-ID images must be nonnegative integer scalar rasters")
            stats = {}
            for mask_id, slices in enumerate(ndimage.find_objects(ids.astype(np.int32)), start=1):
                if slices is None:
                    continue
                region = ids[slices] == mask_id
                cleaned = component_mask(region, self.relative_area)
                yy, xx = np.where(cleaned)
                if not len(yy):
                    continue
                y0, x0 = slices[0].start, slices[1].start
                lower = [int(xx.min()+x0), int(yy.min()+y0)]
                upper = [int(xx.max()+x0+1), int(yy.max()+y0+1)]
                stats[str(mask_id)] = dict(raw_pixels=int(region.sum()), pixels=int(cleaned.sum()),
                    bbox=lower+upper, touches_border=bool(lower[0] == 0 or lower[1] == 0
                        or upper[0] == ids.shape[1] or upper[1] == ids.shape[0]))
            payload["frames"][str(int(frame["view_index"]))] = stats
        return payload

    def object_mask(self, scene: Mapping[str, Any], frame: Mapping[str, Any], mask_id: int) -> np.ndarray:
        with Image.open(frame_path(scene, frame, "instance_id")) as image:
            ids = np.asarray(image)
        return component_mask(ids == int(mask_id), self.relative_area)


def select_object_views(
    frames: Sequence[Mapping[str, Any]],
    statistics: Mapping[str, Any],
    mask_id: int,
    *,
    count: int,
    center_world: np.ndarray,
    rng: np.random.Generator,
    min_pixels: int = 4,
    min_relative_area: float = .05,
    anchor_pool: int = 3,
) -> tuple[list[int], dict[str, Any]]:
    """Pick a near-best anchor, then reliable views with new viewing angles.

    Requested count is an upper bound. We never pad it with unreliable or
    duplicate images. Camera translations are already in dataset world meters.
    """
    if count < 1 or min_pixels < 1 or anchor_pool < 1 or not 0 <= min_relative_area <= 1:
        raise ValueError("invalid object view-selection parameters")
    entries = []
    for frame in frames:
        index = int(frame["view_index"])
        stats = statistics["frames"].get(str(index), {}).get(str(int(mask_id)), {})
        area = int(stats.get("pixels", 0))
        if area:
            entries.append((index, area, frame))
    best = max((area for _, area, _ in entries), default=0)
    threshold = max(int(min_pixels), float(best) * float(min_relative_area))
    candidates = [entry for entry in entries if entry[1] >= threshold]
    candidates.sort(key=lambda entry: (-entry[1], entry[0]))
    if not candidates:
        return [], dict(best_pixels=best, required_pixels=threshold, eligible_views=0)
    # A weak supplementary view cannot become the anchor just because fewer
    # than anchor_pool good images exist.
    anchors = [entry for entry in candidates if entry[1] >= .8 * best][:anchor_pool]
    anchor = anchors[int(rng.integers(len(anchors)))][0]
    center = np.asarray(center_world, dtype=np.float64).reshape(3)
    directions = {}
    for index, _, frame in candidates:
        direction = np.asarray(frame["camera"]["camera_to_world"], dtype=np.float64)[:3, 3] - center
        norm = np.linalg.norm(direction)
        directions[index] = direction / norm if norm > 1e-12 else np.zeros(3)
    selected = [anchor]
    remaining = [entry for entry in candidates if entry[0] != anchor]
    while remaining and len(selected) < count:
        def score(entry):
            index, area, _ = entry
            novelty = min(float(1 - np.clip(np.dot(directions[index], directions[i]), -1, 1)) * .5 for i in selected)
            return (math.sqrt(area/best) * (.15 + .85*novelty), area, -index)
        chosen = max(remaining, key=score)
        selected.append(chosen[0])
        remaining.remove(chosen)
    return selected, dict(best_pixels=best, required_pixels=threshold, eligible_views=len(candidates),
        requested_views=int(count), selected_views=selected,
        selected_pixels={str(i):int(statistics["frames"][str(i)][str(mask_id)]["pixels"]) for i in selected},
        anchor_view=anchor, selection_policy="object_mask_anchor_angular_diversity_v1")
