"""Instance-based similar-view selection for multi-view scene sampling.

Legacy comparison helper. Production selection uses view_selection.py.

The sampler keeps the first view supplied by the Dataset as the anchor.
Companion views are ranked first by the Jaccard similarity of their
visible instance-ID lists, then by the similarity of the instances' image-area
fractions. No depth, camera projection, or reconstructed 3D point is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _InstanceProfile:
    instance_ids: frozenset[int]
    area_fractions: dict[int, float]


class InstanceSimilarityViewSelector:
    """Rank companion views by visible instances and their image areas."""

    def __init__(self, source) -> None:
        self.source = source

    def select(
        self,
        frames: list[dict[str, Any]],
        keep_count: int,
        image_size: int,
        *,
        anchor_index: int,
    ) -> list[int]:
        """Rank all remaining cameras against a randomly chosen anchor.

        ``anchor_index`` is quality sampled by the Dataset from all scene
        cameras. This selector deliberately does not apply that quality score
        to its companion-view ranking.
        Every other camera is compared directly with that anchor. The score is
        the tuple ``(instance-list Jaccard, instance-area histogram IoU)``.
        Original camera order breaks exact ties.

        ``image_size`` remains in the hook contract but is intentionally
        unused because areas are normalized by each source mask's pixel count.
        """

        del image_size
        total = len(frames)
        if not 1 <= keep_count <= total:
            raise ValueError(
                f"keep_count must be in [1, {total}], got {keep_count}"
            )
        if not 0 <= anchor_index < total:
            raise ValueError(
                f"anchor_index must be in [0, {total}), got {anchor_index}"
            )
        if keep_count == 1:
            return [
                anchor_index,
                *(index for index in range(total) if index != anchor_index),
            ]

        profiles = [self._profile(frame) for frame in frames]
        anchor = profiles[anchor_index]
        ranked = sorted(
            (index for index in range(total) if index != anchor_index),
            key=lambda candidate: (
                self._pair_score(anchor, profiles[candidate]),
                -candidate,
            ),
            reverse=True,
        )
        return [anchor_index, *ranked]

    def _profile(self, frame: dict[str, Any]) -> _InstanceProfile:
        instance_mask = np.asarray(self.source.load_instance_id(frame))
        if instance_mask.ndim != 2 or instance_mask.size == 0:
            raise ValueError("Instance-ID image must be a non-empty 2D array")
        instance_ids, counts = np.unique(instance_mask, return_counts=True)
        denominator = float(instance_mask.size)
        area_fractions = {
            int(instance_id): float(count) / denominator
            for instance_id, count in zip(instance_ids.tolist(), counts.tolist())
            if int(instance_id) != 0
        }
        return _InstanceProfile(
            instance_ids=frozenset(area_fractions),
            area_fractions=area_fractions,
        )

    @staticmethod
    def _pair_score(
        first: _InstanceProfile,
        second: _InstanceProfile,
    ) -> tuple[float, float]:
        union_ids = first.instance_ids | second.instance_ids
        if not union_ids:
            return 1.0, 1.0
        list_similarity = float(
            len(first.instance_ids & second.instance_ids)
        ) / float(len(union_ids))
        area_intersection = sum(
            min(
                first.area_fractions.get(instance_id, 0.0),
                second.area_fractions.get(instance_id, 0.0),
            )
            for instance_id in union_ids
        )
        area_union = sum(
            max(
                first.area_fractions.get(instance_id, 0.0),
                second.area_fractions.get(instance_id, 0.0),
            )
            for instance_id in union_ids
        )
        area_similarity = (
            area_intersection / area_union if area_union > 0.0 else 1.0
        )
        return list_similarity, area_similarity


__all__ = ["InstanceSimilarityViewSelector"]
