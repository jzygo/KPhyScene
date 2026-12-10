"""Inference selection policies over the shared region and quality analysis."""
from __future__ import annotations

import numpy as np

from multi_view_trellisv2_common import view_selection as shared
from multi_view_trellisv2_common.scene_io import FrameSource


def sample_proportional(analysis: shared.Analysis, max_views: int, seed: int) -> dict:
    """Allocate by cluster size, then draw by fixed quality ranks in each cluster.

    Largest remainders fill the integer budget; ties follow cluster order.
    A cluster may receive zero views when the budget is small.
    """
    sizes = np.array([len(group) for group in analysis.clusters])
    total = int(sizes.sum())
    budget = min(max_views, total)
    numerators = budget * sizes
    budgets = numerators // total
    remainder_order = np.argsort(-(numerators % total), kind="stable")
    budgets[remainder_order[:int(budget - budgets.sum())]] += 1

    rng = np.random.default_rng(seed)
    selected = [
        position
        for group, count in zip(analysis.clusters, budgets)
        for position in shared.sample_ranked_views(analysis.quality, group, int(count), rng)
    ]
    return {
        "strategy": "region_proportional_quality_linear_rank_v1",
        "seed": int(seed),
        "max_views": int(max_views),
        "cluster_sizes": sizes.tolist(),
        "cluster_budgets": budgets.tolist(),
        "positions": selected,
    }


def select_scene_views(scene: dict, max_views: int, seed: int, *,
                       strategy: str = "region", workers: int = 4) -> dict:
    sampler = {"region": shared.sample, "proportional": sample_proportional}[strategy]
    # Selection and inference must decode the same committed depth/mask rasters.
    source = FrameSource(scene.get("_dtt_root") or scene.get("scene_root") or ".")
    return shared.select_scene_views(scene, max_views, seed, workers=workers, sampler=sampler, source=source)
