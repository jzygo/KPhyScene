"""Deterministic scene and view-count selection, independent of models."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
import random
from pipeline.config import PipelineConfig
from pipeline.contracts import SceneTask


def _load_scene_pool(config: PipelineConfig, scene_ids: Sequence[str] | None = None) -> list[str]:
    from pipeline.datasets.front3d import SUBSET, discover_scenes
    from multi_view_trellisv2_common.scene_index import SceneIndex, scene_manifest_path

    subsets = set(config.inference.subsets)
    scenes = discover_scenes(config.paths) if SUBSET in subsets else []
    indexed_subsets = subsets - {SUBSET}
    root = Path(config.paths.dataset_root).expanduser().resolve()
    if scene_ids and "process" in indexed_subsets:
        # Exact IDs can also select staged scenes outside the evaluation split.
        indexed_subsets.remove("process")
        scenes.extend(
            scene_id for scene_id in scene_ids
            if scene_id.startswith("gen__") and Path(scene_id).name == scene_id
            and scene_manifest_path(root / scene_id, "process").is_file()
        )
    if indexed_subsets:
        index = SceneIndex.build(
            root, subsets=indexed_subsets, art_split="test",
            process_split="test", process_gen_only=True,
        )
        scenes.extend(entry.scene_id for entry in index.scenes)
    if not scenes and not scene_ids:
        raise RuntimeError(f"no eligible scenes for subsets {sorted(subsets)}")
    return sorted(set(scenes))


def _select_tasks(
    config: PipelineConfig,
    *,
    num_scenes: int | None,
    scene_ids: Sequence[str] | None,
    view_selection: str = "region",
    test_only: bool = False,
) -> list[SceneTask]:
    rng = random.Random(int(config.inference.seed))
    if scene_ids:
        selected = list(map(str, scene_ids))
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate requested scene IDs")
        pool = _load_scene_pool(config, None if test_only else selected)
        missing = sorted(set(selected) - set(pool))
        if missing:
            raise KeyError(f"requested scenes are absent from the configured sources: {missing}")
    elif num_scenes is None:
        selected = _load_scene_pool(config)
    else:
        count = int(num_scenes)
        if count < 1:
            raise ValueError("--num-scenes must be positive")
        pool = _load_scene_pool(config)
        if set(config.inference.subsets) == {"process"}:
            rng.shuffle(pool)
            selected = pool[:count]
        else:
            if count > len(pool):
                raise ValueError(f"requested {count} scenes but only {len(pool)} are eligible")
            selected = rng.sample(pool, count)
    from pipeline.methods import requirements
    limit = requirements(config.method).max_views
    buckets = tuple(min(int(value), limit) if limit else int(value) for value in config.inference.view_buckets)
    return [
        SceneTask(
            ordinal=index,
            scene_id=scene_id,
            view_count=1 if scene_id.startswith("3DFRONT__") else rng.choice(buckets),
            seed=int(config.inference.seed) + index * 1_000_003,
            view_selection=view_selection,
        )
        for index, scene_id in enumerate(selected)
    ]
