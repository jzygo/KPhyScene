"""Single-view 3DFRONT training inputs for the TRELLIS.2 stages."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Any


def choose_front3d(probability: float, *, seed: int, step: int, rank: int, purpose: str = "train") -> bool:
    """Choose once per rank/step, independently of view buckets and retries."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("front3d_probability must be in [0, 1]")
    domain = "stage1-source" if purpose == "train" else f"stage1-source-{purpose}"
    return random.Random(f"{domain}:{seed}:{step}:{rank}").random() < probability


def front3d_split_files(paths: Any) -> tuple[Path, ...]:
    """Return the room list followed by the test lists to exclude."""
    train_list = getattr(paths, "front3d_train_room_ids", None)
    test_list = getattr(paths, "front3d_test_room_ids", None)
    if train_list:
        split_files = [Path(train_list).expanduser()]
    else:
        dataset_root = Path(paths.front3d_render_root).expanduser().resolve().parent
        split_files = [dataset_root / "midi_room_ids.json", dataset_root / "midi_test_room_ids.json"]
    if test_list:
        test_path = Path(test_list).expanduser()
        if test_path not in split_files[1:]:
            split_files.append(test_path)
    return tuple(split_files)


def _read_room_ids(path: Path) -> set[str]:
    rooms = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rooms, list) or not all(isinstance(room, str) for room in rooms):
        raise ValueError(f"expected a JSON list of 3DFRONT room IDs in {path}")
    return set(rooms)


class Front3DTrainingSource:
    """Reuse pipeline's native reader and the already loaded frozen models.

    Each draw has a fresh single-frame manifest/index. The previous draw's
    staging files are removed at the next draw; they remain available while
    Stage1Dataset prepares targets/crops and the caller consumes that sample.
    Per-rank temporary directories avoid stale camera caches and write races.
    """

    def __init__(self, paths: Any, *, rank: int) -> None:
        self.paths = paths
        self.rank = int(rank)
        self._scene_ids: list[str] | None = None
        self._staging: TemporaryDirectory | None = None

    @property
    def scene_ids(self) -> list[str]:
        if self._scene_ids is None:
            from pipeline.datasets.front3d import discover_scenes

            train_file, *test_files = front3d_split_files(self.paths)
            train_rooms = _read_room_ids(train_file)
            for test_file in test_files:
                train_rooms.difference_update(_read_room_ids(test_file))
            scenes = discover_scenes(self.paths, room_ids=train_rooms)
            if not scenes:
                raise RuntimeError(f"no eligible 3DFRONT training rooms from {train_file}")
            self._scene_ids = scenes
        return self._scene_ids

    def prepare(
        self, shared_dataset: Any, *, seed: int, step: int,
        resample_attempt: int, scene_id: str | None = None,
    ) -> tuple[Any, str]:
        rng = random.Random(f"stage1-front3d:{seed}:{step}:{self.rank}:{resample_attempt}")
        if scene_id is None:
            scene_id = rng.choice(self.scene_ids)
        elif scene_id not in self.scene_ids:
            raise ValueError(f"3DFRONT scene is not in the training pool: {scene_id}")

        from depth_to_translation.data import DepthTranslationDataset
        from pipeline.datasets.front3d import prepare_scene

        view_seed = rng.randrange(2**63)
        self.close()
        scratch = Path(self.paths.output_dir).expanduser() / "dtt_cache" / "front3d"
        scratch.mkdir(parents=True, exist_ok=True)
        self._staging = TemporaryDirectory(prefix=f"rank_{self.rank}_", dir=scratch)
        root = prepare_scene(
            self.paths, scene_id, Path(self._staging.name),
            seed=view_seed, view_count=1, rgb_variant="rerender",
        )
        config = deepcopy(shared_dataset.config)
        config.dataset_root = str(root.parent)
        config.index_path = str(root.parent / "scene_index.json")
        config.subsets = ("3DFRONT",)
        config.min_views = 1
        config.view_buckets = (1,)
        config.__post_init__()
        shared_dataset._ensure_models()
        dataset = DepthTranslationDataset(
            config, device=shared_dataset.device, require_depth=True,
            da3=shared_dataset.da3, vecsetx=shared_dataset.vecsetx,
            dino=shared_dataset.dino,
            geometry_provider=getattr(shared_dataset, "geometry_provider", None),
        )
        return dataset, scene_id

    def close(self) -> None:
        if self._staging is not None:
            self._staging.cleanup()
            self._staging = None
