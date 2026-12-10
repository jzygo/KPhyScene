"""Lightweight Art scenes, cached common view analysis and visible object draws.

No mesh conversion or neural model is needed. A snapshot freezes scene membership
while the source export continues growing. Existing view-selection policy is used
without changing its region boundaries, ranking or maximum-view semantics.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .art import read_art_scene
from .scene_index import SceneEntry, SceneIndex, art_render_roots
from .scene_io import FrameSource
from .taxonomy import is_semantic_background_category
from . import view_selection


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class ArtViewDraw:
    scene: dict
    native_objects: dict[str, dict]
    objects: list[dict]
    frames: list[dict]
    source: FrameSource
    selection: dict

    def mask(self, frame, obj):
        return self.source.load_instance_id(frame) == int(obj["mask_id"])


class ArtScenePool:
    """Load native Art with the same scene, frame and view APIs as Stage1.

    Objects are eligible if they meet min_visible_pixels in at least one
    selected view. This threshold never removes individual views from a query:
    consumers should keep every selected frame with any marked pixels.
    """

    def __init__(self, render_root, cache_root, *, split="train",
                 require_views=64,
                 workers=4, use_metric_depth=True, min_visible_pixels=1,
                 snapshot_path=None, scene_limit=None, max_cached_scenes=2):
        if min_visible_pixels < 1:
            raise ValueError("min_visible_pixels must be positive")
        self.root = Path(render_root).expanduser().resolve()
        roots = art_render_roots(self.root, split)
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.workers, self.use_metric_depth = workers, use_metric_depth
        self.min_visible_pixels = min_visible_pixels
        self.max_cached_scenes = max_cached_scenes
        contract = dict(render_roots=[str(root) for root in roots], require_views=require_views,
                        use_metric_depth=use_metric_depth, scene_limit=scene_limit)
        snapshot = Path(snapshot_path) if snapshot_path else None
        if snapshot and snapshot.is_file():
            payload = json.loads(snapshot.read_text())
            if payload.get("contract") != contract:
                raise ValueError(f"scene snapshot configuration changed: {snapshot}")
            entries = [SceneEntry(**entry) for entry in payload["scenes"]]
        else:
            entries = []
            for root in roots:
                index = SceneIndex.build(root, self.cache_root / f"scene_index_{root.parent.name}.json",
                                         subsets=("art",), workers=workers,
                                         require_views=require_views, require_depth=use_metric_depth)
                entries.extend(index.scenes)
            if scene_limit:
                # Spread a development subset across room types, rather than
                # taking only bathrooms from a lexicographically sorted index.
                order = sorted(entries, key=lambda e: hashlib.sha256(e.scene_id.encode()).digest())
                entries = sorted(order[:scene_limit], key=lambda e: e.scene_id)
            payload = dict(format="art_scene_snapshot_v2", contract=contract,
                           scenes=[asdict(entry) for entry in entries])
            if snapshot:
                atomic_json(snapshot, payload)
        self.signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.entries = entries
        if not self.entries:
            raise RuntimeError(f"No complete Art scenes in {split} split at {self.root}")
        self._loaded = OrderedDict()

    def _load(self, entry):
        if entry.path not in self._loaded:
            scene = read_art_scene(entry.path, cache_root=self.cache_root, load_meshes=False)
            paths = [Path(scene["source"][name]) for name in ("scene", "cameras")]
            stats = [p.stat() for p in paths]
            if (sum(s.st_size for s in stats) != entry.manifest_size or
                    sum(s.st_mtime_ns for s in stats) != entry.manifest_mtime_ns):
                raise RuntimeError(f"Source scene changed after snapshot: {entry.scene_id}")
            native = json.loads(paths[0].read_text())
            originals = {o["id"]: o for o in native["objects"]}
            objects = [o for o in scene["objects"] if not o.get("is_background")
                       and int(o["mask_id"]) > 0 and o["object_id"] in originals
                       and not is_semantic_background_category(o.get("category"))]
            key = hashlib.sha256(json.dumps([
                "art_common_view_analysis_v1", entry.manifest_size,
                entry.manifest_mtime_ns, entry.path, self.use_metric_depth,
                asdict(view_selection.Config())], sort_keys=True).encode()).hexdigest()
            path = self.cache_root / "view_analysis" / f"{key}.json"
            source = FrameSource(entry.path)
            if path.is_file():
                cached = json.loads(path.read_text())
            else:
                features = view_selection.read_features(
                    Path(entry.path), scene, [o["mask_id"] for o in objects],
                    workers=self.workers, source=source, use_depth=self.use_metric_depth)
                analysis = view_selection.analyze(features)
                cached = dict(clusters=analysis.clusters, quality=analysis.quality.tolist(),
                              counts=features.raw_counts)
                atomic_json(path, cached)
                source._cache.clear()
            analysis = SimpleNamespace(clusters=cached["clusters"],
                                       quality=np.asarray(cached["quality"]))
            counts = [{int(k): int(v) for k, v in row.items()} for row in cached["counts"]]
            self._loaded[entry.path] = scene, originals, objects, analysis, counts
            while len(self._loaded) > self.max_cached_scenes:
                self._loaded.popitem(last=False)
        self._loaded.move_to_end(entry.path)
        return self._loaded[entry.path]

    def draw(self, rng, max_views):
        entry = self.entries[int(rng.integers(len(self.entries)))]
        scene, originals, objects, analysis, counts = self._load(entry)
        selection = view_selection.sample(analysis, int(max_views), int(rng.integers(2**31)))
        positions = selection["positions"]
        visible = [o for o in objects if any(counts[i].get(int(o["mask_id"]), 0)
                                            >= self.min_visible_pixels for i in positions)]
        frames = [scene["frames"][i] for i in positions]
        return ArtViewDraw(scene, originals, visible, frames, FrameSource(entry.path), selection)
