"""Art-only object draws, shared view policy, GT frames and motion targets."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from .art import _transform, read_art_scene
from .articulation import (
    Articulation,
    UnusableArticulation,
    build_articulation,
    pose_part_vertices,
)
from .scene_io import FrameSource
from .scene_index import art_render_roots
from .taxonomy import is_semantic_background_category
from . import view_selection


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def asset_validation_split(asset_id: str, fraction: float, seed: int) -> bool:
    value = hashlib.sha256(f"{seed}:{asset_id}".encode()).digest()
    return int.from_bytes(value[:8], "big") / 2**64 < fraction


def load_art_object_index(render_root: Path, *, require_views=64, workers=16):
    """Build shared object metadata from the published scene ledger."""
    root = render_root.parent
    committed = {
        row["scene_id"]: row
        for line in (root / "render_manifest.jsonl").read_text().splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if row["camera_count"] == require_views
    }
    rows = [committed[name] for name in sorted(committed)]
    # Scene content hashes are already published; cameras and filesystem
    # timestamps do not affect the object metadata collected here.
    signature = hashlib.sha256(json.dumps([
        str(render_root),
        [(row["scene_id"], row["scene_sha256"]) for row in rows],
    ]).encode()).hexdigest()
    path = root / "_aux" / "training" / "object_index.json"
    if path.is_file():
        payload = json.loads(path.read_text())
        if payload["signature"] == signature:
            return payload["targets"]

    def collect(row):
        native = json.loads((root / row["scene"]).read_text())
        return [
            {
                "scene_path": str(render_root / row["scene_id"]),
                "object_id": obj["id"],
                "asset_id": f"{obj.get('source_dataset')}:{obj.get('asset_id', obj['annotation'])}",
                "annotation": obj["annotation"],
            }
            for obj in native["objects"]
            if obj.get("annotation")
        ]

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="art-object-index") as pool:
        groups = tqdm(pool.map(collect, rows), total=len(rows),
                      desc="Building object index", unit="scene")
        targets = [target for group in groups for target in group]
    atomic_json(path, {"signature": signature, "targets": targets})
    return targets


def gt_object_frame(
    vertices_world,
    first_from_world,
    rng,
    *,
    bound=0.33,
    center_std=0.03,
    center_clip=0.08,
    scale_log_std=0.05,
):
    """GT current AABB centre plus extent-relative translation/scale noise.

    Noise moves the coordinate origin, not the physical mesh. The same frame
    must transform geometry, axes, ranges and cameras. A containment guard
    keeps the whole GT surface inside [-.49,.49] without triangle clipping.
    """
    first = _transform(vertices_world, first_from_world)
    lower, upper = first.min(0), first.max(0)
    extent = float(np.max(upper - lower))
    if not np.isfinite(first).all() or extent <= 1e-8:
        raise ValueError("degenerate/nonfinite GT object")
    clean = (lower + upper) * 0.5
    offset = np.clip(rng.normal(0, center_std, 3), -center_clip, center_clip) * extent
    center = clean + offset
    jitter = float(np.clip(rng.normal(0, scale_log_std), -0.12, 0.12))
    from multi_view_trellisv2_stage1.geometry import (
        normalize_partial_by_predicted_center,
    )

    # Same centre-relative max-radius normalization as Stage2's inherited
    # Stage1 frame, with the noisy GT centre instead of a DTT prediction.
    _, base_scale = normalize_partial_by_predicted_center(
        torch.from_numpy(first), torch.from_numpy(center), bound=bound
    )
    radius = max(
        float(base_scale) * math.exp(jitter),
        float(np.max(np.abs(first - center))) / 0.49,
    )
    local_from_first = np.eye(4)
    local_from_first[:3, :3] /= radius
    local_from_first[:3, 3] = -center / radius
    local_from_world = local_from_first @ np.asarray(first_from_world)
    return local_from_world, {
        "gt_center_first": clean.tolist(),
        "center_first": center.tolist(),
        "center_offset_first_m": offset.tolist(),
        "reference_extent_m": extent,
        "meters_per_local_unit": radius,
        "scale_log_jitter": jitter,
        "canonical_bound": bound,
        "local_from_world": local_from_world.tolist(),
    }


@dataclass
class ArtObjectSample:
    vertices: np.ndarray
    faces: np.ndarray
    face_parts: np.ndarray
    rig: Articulation
    images: torch.Tensor
    intrinsics: torch.Tensor
    local_from_cameras: torch.Tensor
    metadata: dict
    dual_grid: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    depth_observation: dict | None = None


class ArtDrawExhausted(RuntimeError):
    """No usable object/view combination was found within one draw's budget."""

    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.attempts = attempts


class ArtObjectDataset(Dataset):
    """Deterministic (epoch, draw) sampling from the selected room split."""

    def __init__(
        self,
        render_root,
        cache_root,
        *,
        split="train",
        seed=92,
        view_buckets=(1, 2, 4, 8, 16),
        workers=4,
        index_workers=16,
        require_views=64,
        max_joints=16,
        image_size=512,
        center_noise_std=0.03,
        center_noise_clip=0.08,
        scale_log_std=0.05,
        canonical_bound=0.33,
        include_depth_observation=False,
        max_attempts=64,
        object_targets=None,
    ):
        self.root = Path(render_root).expanduser().resolve()
        roots = art_render_roots(self.root, split)
        self.cache_root = Path(cache_root).resolve()
        self.seed, self.split = seed, split
        self.view_buckets = tuple(view_buckets)
        self.workers, self.max_joints, self.image_size = workers, max_joints, image_size
        self.include_depth_observation = include_depth_observation
        self.noise = dict(
            bound=canonical_bound,
            center_std=center_noise_std,
            center_clip=center_noise_clip,
            scale_log_std=scale_log_std,
        )
        self.max_attempts = max_attempts
        if object_targets is None:
            self.object_targets = [
                target
                for root in roots
                for target in load_art_object_index(root, require_views=require_views, workers=index_workers)
            ]
            self.targets = self.object_targets
        else:
            self.object_targets = object_targets
            self.targets = [
                target for target in object_targets
                if Path(target["scene_path"]).resolve().parent in roots
            ]
        if not self.targets:
            raise RuntimeError(f"No art objects in {split} split")
        self._scenes = OrderedDict()

    def __len__(self):
        return len(self.targets)

    @cached_property
    def _targets_by_scene(self):
        result = {}
        for target in self.targets:
            result.setdefault(target["scene_path"], {})[target["object_id"]] = target
        return result

    def _scene(self, path, *, analyze=False):
        if path not in self._scenes:
            scene = read_art_scene(path, cache_root=self.cache_root, load_meshes=False,
                                   load_materials=False)
            self._scenes[path] = scene, None
            if len(self._scenes) > 2:
                self._scenes.popitem(last=False)
        scene, analysis = self._scenes[path]
        if analyze and analysis is None:
            source = FrameSource(path)
            key = hashlib.sha256(
                json.dumps(
                    [
                        "region_quality_linear_rank_foreground_v2",
                        [
                            (str(p), Path(p).stat().st_mtime_ns)
                            for p in (
                                scene["source"]["scene"],
                                scene["source"]["cameras"],
                            )
                        ],
                        vars(view_selection.Config()),
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            cache = self.cache_root / "view_analysis" / f"{key}.json"
            if cache.is_file():
                analysis = SimpleNamespace(**json.loads(cache.read_text()))
            else:
                ids = [
                    o["mask_id"]
                    for o in scene["objects"]
                    if o["mask_id"] > 0
                    and not o["is_background"]
                    and not is_semantic_background_category(o.get("category"))
                ]
                # Reuse the exact common feature extraction, clustering and
                # quality ranking. Only the deterministic analysis is cached.
                features = view_selection.read_features(
                    Path(path), scene, ids, workers=self.workers, source=source
                )
                full = view_selection.analyze(features)
                analysis = SimpleNamespace(clusters=full.clusters, quality=full.quality)
                atomic_json(
                    cache, {"clusters": full.clusters, "quality": full.quality.tolist()}
                )
                source._cache.clear()
            analysis.quality = np.asarray(analysis.quality)
            self._scenes[path] = scene, analysis
        self._scenes.move_to_end(path)
        return self._scenes[path]

    def _draw_targets(self, rng):
        return self.targets

    def _fallback_targets(self, target):
        return self._targets_by_scene[target["scene_path"]]

    def _accept_annotation(self, annotation):
        """Allow task-specific exclusions to use the invisible-object fallback."""
        return True

    def __getitem__(self, key):
        epoch, draw = key if isinstance(key, tuple) else (0, int(key))
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, int(epoch), int(draw)])
        )
        targets = self._draw_targets(rng)
        errors = []
        for _ in range(self.max_attempts):
            t = targets[int(rng.integers(len(targets)))]
            try:
                sample = self._prepare(t, rng, epoch, draw)
                if sample is None:
                    raise ArtDrawExhausted(
                        "no usable training object in the selected scene views",
                        len(errors) + 1,
                    )
                sample.metadata["sample_attempts"] = len(errors) + 1
                return sample
            except (UnusableArticulation, OSError, ValueError, KeyError) as exc:
                errors.append(f"{t['object_id']}: {type(exc).__name__}: {exc}")
        raise ArtDrawExhausted(
            f"Art draw failed after {self.max_attempts} attempts: "
            + "; ".join(errors[-5:]),
            self.max_attempts,
        )

    def _prepare(self, t, rng, epoch, draw, *, selection=None, source=None):
        scene, analysis = self._scene(t["scene_path"])
        obj = next(o for o in scene["objects"] if o["object_id"] == t["object_id"])
        annotation = json.loads(Path(obj["art"]["annotation"]).read_text())
        accepted = self._accept_annotation(annotation)
        # Validate before loading a potentially large mesh or image crop.
        if accepted:
            build_articulation(
                annotation,
                obj["art"]["joint_values"],
                np.eye(4),
                max_joints=self.max_joints,
            )
        try_other_objects = selection is None
        if selection is None:
            _, analysis = self._scene(t["scene_path"], analyze=True)
            count = int(rng.choice(self.view_buckets))
            selection = view_selection.sample(analysis, count, int(rng.integers(2**31)))
            source = FrameSource(t["scene_path"])
        frames = [scene["frames"][i] for i in selection["positions"]]
        instance_ids = [source.load_instance_id(f) for f in frames]
        masks = [ids == obj["mask_id"] for ids in instance_ids]
        visible = [i for i, m in enumerate(masks) if m.any()]
        if not accepted or not visible:
            # A replacement must not recursively retry rejected candidates.
            if not try_other_objects:
                return None
            targets = self._fallback_targets(t)
            visible_ids = set().union(*(np.unique(ids) for ids in instance_ids))
            candidates = [
                targets[o["object_id"]] for o in scene["objects"]
                if o["object_id"] in targets and o["mask_id"] in visible_ids
                and o["object_id"] != t["object_id"]
            ]
            for index in rng.permutation(len(candidates)):
                try:
                    sample = self._prepare(
                        candidates[index], rng, epoch, draw,
                        selection=selection, source=source,
                    )
                    if sample is not None:
                        return sample
                except (UnusableArticulation, OSError, ValueError, KeyError):
                    continue
            return None
        with np.load(obj["art"]["mesh"], allow_pickle=False) as z:
            vertices, faces = z["v"], z["f"].astype(np.int64)
            vp, fp = z["vp"], z["fp"]
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not len(vertices)
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or not np.isfinite(vertices).all()
            or faces.min() < 0
            or faces.max() >= len(vertices)
            or vp.shape != (len(vertices),)
            or fp.shape != (len(faces),)
        ):
            raise UnusableArticulation("invalid labelled triangle mesh")
        if (
            vp.min() < 0
            or vp.max() >= len(annotation["parts"])
            or fp.min() < 0
            or fp.max() >= len(annotation["parts"])
        ):
            raise UnusableArticulation("invalid mesh part indices")
        posed = pose_part_vertices(vertices, vp, annotation, obj["art"]["joint_values"])
        world_from_asset = np.asarray(obj["world_from_model"], np.float64)
        vertices_world = _transform(posed, world_from_asset)
        first_from_world = np.linalg.inv(
            np.asarray(frames[0]["camera"]["camera_to_world"])
        )
        noise = (
            self.noise
            if self.split != "validation"
            else {**self.noise, "center_std": 0.0, "scale_log_std": 0.0}
        )
        local_from_world, meta = gt_object_frame(
            vertices_world, first_from_world, rng, **noise
        )
        H = local_from_world @ world_from_asset
        rig = build_articulation(
            annotation, obj["art"]["joint_values"], H, max_joints=self.max_joints
        )
        from multi_view_trellisv2_stage1.conditioning import crop_object_views

        images = torch.stack(
            [
                torch.from_numpy(source.load_rgb(frames[i]).copy())
                .permute(2, 0, 1)
                .float()
                / 255
                for i in visible
            ]
        )
        intrinsics = torch.tensor(
            np.asarray([frames[i]["camera"]["intrinsic"] for i in visible]),
            dtype=torch.float32,
        )
        crops = crop_object_views(
            images,
            [masks[i] for i in visible],
            intrinsics,
            output_size=self.image_size,
            include_states=False,
        )
        camera_local = np.asarray(
            [
                local_from_world
                @ np.asarray(frames[visible[int(i)]]["camera"]["camera_to_world"])
                for i in crops.view_indices
            ]
        )
        meta.update(
            scene_id=scene["scene_id"],
            object_id=t["object_id"],
            asset_id=t["asset_id"],
            category=obj.get("category"),
            subset="art",
            epoch=int(epoch),
            draw=int(draw),
            selected_view_indices=[int(f["view_index"]) for f in frames],
            object_visible_view_indices=[
                int(frames[visible[int(i)]]["view_index"]) for i in crops.view_indices
            ],
            view_selection_strategy=selection["strategy"],
            joint_values=obj["art"]["joint_values"],
            annotation=obj["art"]["annotation"],
            mesh=obj["art"]["mesh"],
            local_from_asset=H.tolist(),
            world_from_local=np.linalg.inv(local_from_world).tolist(),
        )
        observation = None
        if self.include_depth_observation:
            selected = [frames[visible[int(i)]] for i in crops.view_indices]
            observation = {
                "images": images[crops.view_indices],
                "frames": selected,
                "truth_depth": [source.load_metric_depth(f) for f in selected],
                "scene": {
                    k: scene[k]
                    for k in ("subset", "_dtt_root", "depth_metadata", "scene")
                },
                "crop_masks": crops.masks,
            }
        return ArtObjectSample(
            _transform(vertices_world, local_from_world).astype(np.float32),
            faces,
            fp,
            rig,
            crops.images,
            crops.intrinsics,
            torch.tensor(camera_local, dtype=torch.float32),
            meta,
            depth_observation=observation,
        )


class EpochDrawSampler(Sampler):
    """Rank-disjoint draw seeds; tuples also update persistent loader workers."""

    def __init__(self, samples, rank=0, world_size=1):
        self.samples, self.rank, self.world_size = samples, rank, world_size
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = int(epoch), int(start)

    def __len__(self):
        return max(0, math.ceil(self.samples / self.world_size) - self.start)

    def __iter__(self):
        for step in range(self.start, math.ceil(self.samples / self.world_size)):
            yield self.epoch, step * self.world_size + self.rank
