"""Persistent indexes for formal scenes and native ArticulateRoom renders.

Keep the existing DTT cache schema, completeness checks and scene ordering.
This module has no training or inference dependencies.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ART_DATASET_ROOT = Path("/data2/jizy/phys_world_data_2/joint_data/ArticulateRoom20K_v8")
ART_SPLITS = ("train", "test")
PROCESS_TEST_SCENES = Path(__file__).with_name("split") / "intern_test_scenes.txt"


def merge_staged_subsets(subsets: Iterable[str]) -> list[str]:
    """Load legacy Stage1/2 selections through the unified staging pool."""
    return list(dict.fromkeys(
        "process" if subset in {"gen", "real2sim", "synthetic"} else subset
        for subset in subsets
    ))


def art_render_root(root: str | Path, split: str | None = None) -> Path:
    """Resolve a native split from the dataset, split, render or staging root."""
    if split is not None and split not in ART_SPLITS:
        raise ValueError(f"Invalid ArticulateRoom split: {split}")
    root = Path(root).expanduser().resolve()
    if root.name == "render":
        root = root.parent
    if root.name in ART_SPLITS and (root / "scenes").is_dir():
        return root.parent / (split or root.name) / "render"
    if any((root / name / "scenes").is_dir() for name in ART_SPLITS):
        return root / (split or "train") / "render"
    if (root / "scenes").is_dir() and (root / "render").is_dir():
        # Explicit standalone exports can still be read as training data.
        return root / "test" / "render" if split == "test" else root / "render"
    return ART_DATASET_ROOT.expanduser().resolve() / (split or "train") / "render"


def art_render_roots(root: str | Path, split: str) -> tuple[Path, ...]:
    if split != "all":
        return (art_render_root(root, "test" if split == "validation" else split),)
    render = art_render_root(root)
    if render.parent.name in ART_SPLITS:
        return tuple(render.parent.parent / name / "render" for name in ART_SPLITS)
    return (render,)


def scene_manifest_path(directory: str | Path, subset: str) -> Path:
    return Path(directory) / ("cameras.json" if subset == "art" else "scene_result.json")


def _art_scene_path(directory: Path) -> Path:
    return directory.parent.parent / "scenes" / directory.name / "scene.json"


def _manifest_identity(directory: Path, subset: str) -> tuple[int, int]:
    # Art's cameras and object manifest jointly define a training scene.
    paths = ((scene_manifest_path(directory, subset), _art_scene_path(directory))
             if subset == "art"
             else (scene_manifest_path(directory, subset),))
    stats = [path.stat() for path in paths]
    return sum(stat.st_size for stat in stats), sum(stat.st_mtime_ns for stat in stats)


def _raster_layout(directory: Path, subset: str):
    if subset == "art":
        return ((directory / "RGB", ".jpg", 6),
                (directory / "Segmentation", ".png", 6),
                (directory / "Depth", ".png", 6))
    return tuple((directory / "render" / name, ".png", 4)
                 for name in ("rgb", "instance_id", "depth"))


@dataclass(frozen=True)
class SceneEntry:
    scene_id: str
    subset: str
    path: str
    manifest_size: int
    manifest_mtime_ns: int
    frame_count: int


@dataclass
class SceneIndex:
    """Persistent index of atomically complete scene manifests."""

    root: str
    scenes: tuple[SceneEntry, ...]
    format: str = "depth_to_translation_scene_index_v1"

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> SceneEntry:
        return self.scenes[index]

    @classmethod
    def build(
        cls,
        root: str | Path,
        cache_path: str | Path | None = None,
        *,
        workers: int = 16,
        subsets: Iterable[str] = ("gen", "real2sim", "synthetic"),
        require_views: int = 64,
        require_depth: bool = True,
        art_split: str | None = None,
        process_split: str = "train",
        process_gen_only: bool = False,
    ) -> "SceneIndex":
        root_path = Path(root).expanduser().resolve()
        cache = Path(cache_path).expanduser().resolve() if cache_path else None
        wanted = frozenset(str(s) for s in subsets)
        staged_subsets = wanted - {"art"}
        process = "process" in staged_subsets
        sources = {}
        if staged_subsets:
            sources["staged"] = str(root_path)
        if process:
            if process_split not in ("train", "test"):
                raise ValueError(f"Invalid process split: {process_split}")
            lines = PROCESS_TEST_SCENES.read_text(encoding="utf-8").splitlines()
            test_scene_ids = {
                line for line in map(str.strip, lines) if line and not line.startswith("#")
            }
            sources["process"] = {
                "split": process_split,
                "gen_only": process_gen_only,
                "test_scenes": sorted(test_scene_ids),
            }
        committed_art = None
        if "art" in wanted:
            art_root = art_render_root(root_path, art_split)
            if not art_root.is_dir():
                raise FileNotFoundError(f"ArticulateRoom render root does not exist: {art_root}")
            sources["art"] = str(art_root)
            commit_path = art_root.parent / "render_manifest.jsonl"
            if commit_path.is_file():
                # The selected split has its own ledger of complete renders.
                stat = commit_path.stat()
                sources["art_commit"] = [stat.st_size, stat.st_mtime_ns]
                committed_art = {
                    row["scene_id"]
                    for line in commit_path.read_text().splitlines() if line.strip()
                    for row in [json.loads(line)]
                    if row["camera_count"] == require_views
                }
        if cache is not None and cache.is_file():
            try:
                payload = json.loads(cache.read_text(encoding="utf-8"))
                if (
                    payload.get("format") == cls.format_name()
                    and payload.get("root") == str(root_path)
                    and payload.get("subsets") == sorted(wanted)
                    and payload.get("sources") == sources
                    and payload.get("require_depth") == require_depth
                ):
                    raw = payload.get("scenes", [])
                    entries = tuple(cls._entry_from_json(item) for item in raw)
                    trusted_art_cache = (
                        wanted == {"art"} and committed_art is not None
                        and all(entry.frame_count == require_views for entry in entries)
                    )
                    if entries and (trusted_art_cache or cls._cache_is_current(entries, require_views, wanted, require_depth)):
                        return cls(str(root_path), entries)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass

        directories = []
        if staged_subsets:
            if not root_path.is_dir():
                raise FileNotFoundError(f"Dataset root does not exist: {root_path}")
            with os.scandir(root_path) as items:
                for item in items:
                    if not item.is_dir(follow_symlinks=False):
                        continue
                    if process:
                        if process_gen_only and item.name.split("__", 1)[0] != "gen":
                            continue
                        if (item.name in test_scene_ids) == (process_split == "test"):
                            directories.append((Path(item.path), "process"))
                    else:
                        subset = item.name.split("__", 1)[0]
                        if subset in staged_subsets:
                            directories.append((Path(item.path), subset))
        if "art" in wanted:
            if committed_art is not None:
                directories.extend((art_root / name, "art") for name in sorted(committed_art))
            else:
                directories.extend((Path(item.path), "art") for item in os.scandir(art_root)
                                   if item.is_dir(follow_symlinks=False))

        def inspect(source: tuple[Path, str]) -> SceneEntry | None:
            directory, subset = source
            try:
                size, mtime = _manifest_identity(directory, subset)
                scene_id = f"art__{directory.name}" if subset == "art" else directory.name
                if subset == "art" and committed_art is not None:
                    return SceneEntry(scene_id, subset, str(directory), size, mtime, require_views)
                # An index entry is admitted only when all source products are
                # committed.  Payload contents are checked by the sample
                # loader, while this cheap pass prevents incomplete scenes
                # entering the random pool.
                if require_depth and subset != "art":
                    depth_meta = directory / "render" / "depth_metadata.json"
                    if not depth_meta.is_file() or not (directory / "render" / "depth").is_dir():
                        return None
                # Counting directory entries is two orders of magnitude
                # cheaper than parsing tens of thousands of multi-megabyte
                # manifests.  The selected scene is fully validated when it
                # is loaded; this pass only admits atomically complete 64-
                # view products into the persistent random-sampling pool.
                components = _raster_layout(directory, subset)
                for raster_root, suffix, digits in components if require_depth else components[:2]:
                    names = {item.name for item in os.scandir(raster_root)
                             if item.name.endswith(suffix) and item.is_file(follow_symlinks=False)}
                    if len(names) != require_views or (subset == "art" and names != {
                            f"{i:0{digits}d}{suffix}" for i in range(require_views)}):
                        return None
                return SceneEntry(scene_id, subset, str(directory), size, mtime, require_views)
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                return None

        worker_count = max(1, min(int(workers) if workers else 1, len(directories) or 1))
        if worker_count == 1:
            captured = [inspect(d) for d in directories]
        else:
            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="dtt-index") as pool:
                captured = list(pool.map(inspect, directories))
        entries = tuple(sorted((entry for entry in captured if entry is not None), key=lambda e: e.scene_id))
        if not entries:
            raise RuntimeError(f"No complete scenes found below {root_path}")
        result = cls(str(root_path), entries)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"format": cls.format_name(), "root": str(root_path),
                "subsets": sorted(wanted), "sources": sources, "require_depth": require_depth,
                "scenes": [result._entry_json(e) for e in entries]}, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, cache)
        return result

    @staticmethod
    def format_name() -> str:
        return "depth_to_translation_scene_index_v1"

    @staticmethod
    def _entry_json(entry: SceneEntry) -> dict[str, Any]:
        return {"scene_id": entry.scene_id, "subset": entry.subset, "path": entry.path, "manifest_size": entry.manifest_size, "manifest_mtime_ns": entry.manifest_mtime_ns, "frame_count": entry.frame_count}

    @staticmethod
    def _entry_from_json(value: dict[str, Any]) -> SceneEntry:
        return SceneEntry(str(value["scene_id"]), str(value["subset"]), str(value["path"]), int(value["manifest_size"]), int(value["manifest_mtime_ns"]), int(value["frame_count"]))

    @staticmethod
    def _cache_is_current(
        entries: tuple[SceneEntry, ...],
        require_views: int,
        wanted: frozenset[str],
        require_depth: bool = True,
    ) -> bool:
        try:
            for entry in entries:
                if entry.subset not in wanted or entry.frame_count != require_views:
                    return False
                directory = Path(entry.path)
                if _manifest_identity(directory, entry.subset) != (entry.manifest_size, entry.manifest_mtime_ns):
                    return False
                components = _raster_layout(directory, entry.subset)
                for raster_root, suffix, digits in components if require_depth else components[:2]:
                    if not raster_root.is_dir() or not (raster_root / f"{0:0{digits}d}{suffix}").is_file() or not (raster_root / f"{entry.frame_count - 1:0{digits}d}{suffix}").is_file():
                        return False
                if require_depth and entry.subset != "art" and not (directory / "render/depth_metadata.json").is_file():
                    return False
            return True
        except OSError:
            return False

