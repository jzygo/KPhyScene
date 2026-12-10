"""Online RGB conditions and targets in the pipeline's Stage1 local frame."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch

from depth_to_translation.data import DepthTranslationDataset, EmptyObservationError
from multi_view_trellisv2_common.scene_index import SceneIndex
from multi_view_trellisv2_common.scene_io import read_scene_manifest
from multi_view_trellisv2_common.taxonomy import is_semantic_background_category
from multi_view_trellisv2_stage1.dataset import MAX_SAMPLE_ATTEMPTS, PreparedObject, Stage1Dataset, Stage1SceneSample, _dtt_config
from multi_view_trellisv2_stage2.coarse_geometry import STAGE1_LOCAL_FRAME_CONTRACT, attach_stage1_frame
from multi_view_trellisv2_stage2.coordinates import mesh_vertices_world

from .view_selection import MaskStatsCache, select_object_views
from .config import parse_gpu_ids, training_subsets

TARGET_FRAME_CONTRACT = STAGE1_LOCAL_FRAME_CONTRACT


class _Front3DModelOwner(DepthTranslationDataset):
    """Load shared frozen models without scanning the unused formal dataset."""

    def __init__(self, config, *, device, geometry_provider):
        self.config, self.device = config, device
        self.geometry_provider = geometry_provider
        self.require_depth = True
        self._process_gen_only = True
        self.da3 = self.vecsetx = self.codvae = self.dino = self.selector = None
        self._scene_cache, self._front3d_sources = {}, {}
        self._index = None

    @property
    def index(self):
        # Explicit formal scene requests can still use this model owner.
        if self._index is None:
            self._index = SceneIndex.build(self.config.dataset_root, self.config.index_path,
                workers=self.config.scene_scan_workers, subsets=self.config.subsets,
                require_views=self.config.min_views, require_depth=True, process_gen_only=True)
        return self._index

    @index.setter
    def index(self, value):
        # An evaluation copy shares the models with its own scene index.
        self._index = value


class Stage3Dataset(Stage1Dataset):
    """Select useful observations, then reuse Stage1's DTT/target preparation."""

    def __init__(self, config, *, device=None, rank=0, index=None,
                 dtt_dataset=None, center_predictor=None,
                 asset_cache=None, rgb_cache=None, mask_cache=None):
        super().__init__(config, device=device, rank=rank,
                         dtt_dataset=dtt_dataset, center_predictor=center_predictor)
        self.temporary_root = Path(config.preparation.temporary_dir
                                   or Path(config.paths.output_dir)/"cache_temp")
        self.cache_root = self.temporary_root
        self._workspace: TemporaryDirectory | None = None
        self._index = index
        self._asset_cache, self._rgb_cache = asset_cache, rgb_cache
        self._provided_asset_cache, self._provided_rgb_cache = asset_cache, rgb_cache
        self.mask_cache = mask_cache or MaskStatsCache(self.cache_root/"masks",
            component_relative_area=float(config.data.min_component_relative_area))

    @property
    def dtt_dataset(self):
        if self._dtt_dataset is None:
            self._dtt_config = _dtt_config(self.config)
            self._dtt_config.index_path = None
            self._dtt_config.output_dir = str(self.cache_root / "dtt")
            self._dtt_config.art_view_analysis_cache_dir = None
            self._dtt_config.cache_art_scene_geometry = False
            if self.config.data.front3d_probability == 1.0:
                self._dtt_dataset = _Front3DModelOwner(self._dtt_config, device=self.device,
                    geometry_provider=self._make_geometry_provider())
            else:
                self._dtt_dataset = DepthTranslationDataset(self._dtt_config, device=self.device,
                    geometry_provider=self._make_geometry_provider(), scene_index=self.index,
                    process_gen_only=True)
        return self._dtt_dataset

    @property
    def index(self):
        if self._index is None:
            subsets = training_subsets(self.config.data.subsets)
            self._index = SceneIndex.build(
                self.config.paths.staging_root, workers=max(1, int(self.config.data.workers)),
                subsets=subsets, require_views=64, require_depth=True, process_gen_only=True,
            )
        return self._index

    @property
    def asset_cache(self):
        if self._asset_cache is None:
            from .material_recovery import MaterialAssetCache
            self._asset_cache = MaterialAssetCache(self.cache_root/"assets",
                workers=max(1, int(self.config.data.workers)))
        return self._asset_cache

    @property
    def rgb_cache(self):
        if self._rgb_cache is None:
            from .render_cache import RGBRenderCache
            cfg = self.config.render
            gpu = cfg.gpu_devices
            if gpu is None:
                if self.device.type != "cuda":
                    gpu = "cpu"
                else:
                    raise ValueError("Specify --render-gpus or render.gpu_devices; RGB rendering cannot use training GPUs implicitly")
            if str(gpu).strip().lower() == "cpu":
                gpu = "cpu"
            else:
                # Physical render IDs are independent of the training process's
                # CUDA_VISIBLE_DEVICES. Each Blender worker sees only one GPU;
                # RGBRenderCache serializes ranks assigned to the same device.
                devices = parse_gpu_ids(gpu)
                local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
                gpu = devices[local_rank % len(devices)]
            self._rgb_cache = RGBRenderCache(self.cache_root/"rgb",
                blender_executable=cfg.blender_executable, gpu_devices=gpu,
                timeout_seconds=cfg.timeout_seconds, samples=cfg.samples,
                backend=cfg.backend, threads=cfg.threads)
        return self._rgb_cache

    def __len__(self):
        if self.config.data.front3d_probability == 1.0:
            return len(self.front3d_source.scene_ids)
        return len(self.index.scenes)

    def close(self):
        self.release_sample()

    def release_sample(self):
        """Release only this dataset's temporary sample files, including failures."""
        if self._front3d_source is not None:
            self._front3d_source.close()
            self._front3d_source = None
        self._asset_cache = self._provided_asset_cache
        self._rgb_cache = self._provided_rgb_cache
        if self._dtt_dataset is not None:
            getattr(self._dtt_dataset, "_scene_cache", {}).clear()
        if self._workspace is not None:
            self._workspace.cleanup()
            self._workspace = None

    def _reset_workspace(self):
        self.release_sample()
        self.temporary_root.mkdir(parents=True, exist_ok=True)
        self._workspace = TemporaryDirectory(prefix=f"rank-{self.rank}-", dir=self.temporary_root)
        self.cache_root = Path(self._workspace.name)
        if self._dtt_config is not None:
            self._dtt_config.output_dir = str(self.cache_root / "dtt")

    @property
    def front3d_source(self):
        from multi_view_trellisv2_common.front3d_training import Front3DTrainingSource

        if self._front3d_source is None or self._front3d_source.rank != self.rank:
            if self._front3d_source is not None:
                self._front3d_source.close()
            paths = deepcopy(self.config.paths)
            paths.output_dir = str(self.cache_root)
            self._front3d_source = Front3DTrainingSource(paths, rank=self.rank)
        return self._front3d_source

    def _load_scene(self, entry):
        scene = read_scene_manifest(entry.path, cache_root=self.cache_root/"art")
        scene["_dtt_root"] = str(Path(entry.path))
        return scene

    def _predict_centers(self, sample):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.config.train.precision)
        context = torch.autocast("cuda", dtype=dtype) if self.device.type == "cuda" and dtype else nullcontext()
        with context:
            return super()._predict_centers(sample)

    def _prepare_object(self, *args, **kwargs):
        obj = super()._prepare_object(*args, **kwargs, prepare_spatial_evidence=False)
        return attach_stage1_frame(obj) if obj is not None else None

    @staticmethod
    def _view_center(scene, record):
        # This center chooses complementary cameras; it never defines the target frame.
        sample = SimpleNamespace(scene=scene, subset=scene["subset"],
            metadata={"scene_units_in_meters": float(scene.get("scene", {}).get("units_in_meters", 1.))})
        vertices, _, _ = mesh_vertices_world(sample, SimpleNamespace(record=record))
        return (vertices.min(0)+vertices.max(0))*.5

    def sample(self, step: int, *, scene_id=None, view_count=None,
               randomize_view_count=False, single_object=True, evaluation=False):
        try:
            return self._sample(step, scene_id=scene_id, view_count=view_count,
                randomize_view_count=randomize_view_count, single_object=single_object,
                evaluation=evaluation)
        except BaseException:
            self.release_sample()
            raise

    def _sample(self, step: int, *, scene_id=None, view_count=None,
                randomize_view_count=False, single_object=True, evaluation=False):
        preparation_started = time.perf_counter()
        from multi_view_trellisv2_common.front3d_training import choose_front3d

        training_subsets(self.config.data.subsets)
        observation_step = int(step)+(15485863 if evaluation else 0)
        probability = float(self.config.data.front3d_probability)
        front3d = (str(scene_id).startswith("3DFRONT__") if scene_id is not None else
                   choose_front3d(probability, seed=int(self.config.train.seed),
                                  step=int(step), rank=self.rank,
                                  purpose="evaluation" if evaluation else "train"))
        evaluation_dtt = None
        if evaluation and not front3d:
            evaluation_dtt = self.dtt_dataset.for_evaluation()
        entries = [] if front3d else list(
            (evaluation_dtt.index if evaluation_dtt is not None else self.index).scenes
        )
        if scene_id is not None and not front3d:
            entries = [entry for entry in entries if str(entry.scene_id) == str(scene_id)]
            if not entries:
                raise KeyError(f"scene {scene_id!r} is not in the Stage3 scene index")
        if not entries and not front3d:
            raise RuntimeError("Stage3 scene index is empty")
        base_seed = int(self.config.train.seed)+observation_step*1000003+self.rank*9176
        bucket_rng = np.random.default_rng(base_seed)
        buckets = tuple(int(v) for v in self.config.data.view_buckets)
        count = int(view_count if view_count is not None else bucket_rng.choice(buckets)
                    if randomize_view_count else buckets[int(step)%len(buckets)])
        if front3d:
            count = 1
        failures = []
        attempt_timings = []
        timing_fields = ("scene_seconds", "mask_seconds", "material_seconds",
                         "selection_seconds", "rgb_seconds", "observation_seconds", "prepare_seconds")

        def finish_attempt(outcome):
            timing["outcome"] = outcome
            timing["total_seconds"] = time.perf_counter() - attempt_started
            attempt_timings.append(timing)

        for attempt in range(MAX_SAMPLE_ATTEMPTS):
            self._reset_workspace()
            attempt_started = time.perf_counter()
            rng = np.random.default_rng(base_seed+attempt*104729)
            started = time.perf_counter()
            if front3d:
                try:
                    dtt, selected_id = self.front3d_source.prepare(
                        self.dtt_dataset, seed=int(self.config.train.seed), step=observation_step,
                        resample_attempt=attempt, scene_id=scene_id)
                except ValueError as exc:
                    if "view with foreground instances" in str(exc):
                        failures.append(str(scene_id or "<3DFRONT draw>"))
                        continue
                    raise
                entry = next(e for e in dtt.index.scenes if str(e.scene_id) == selected_id)
            else:
                dtt = evaluation_dtt if evaluation_dtt is not None else self.dtt_dataset
                entry = entries[int(rng.integers(len(entries)))]
            timing = {name: 0.0 for name in timing_fields}
            timing.update(attempt=attempt, scene_id=str(entry.scene_id),
                          scene_path=str(entry.path), view_indices=[], object_mask_ids=[])
            source = self._load_scene(entry)
            timing["scene_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            statistics = self.mask_cache.get(source)
            timing["mask_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            scene = source if front3d else self.asset_cache.prepare_scene(source)
            timing["material_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            records = [r for r in scene.get("objects", ()) if not r.get("is_background", False)
                and not is_semantic_background_category(r.get("category"))
                and r.get("material_recovery", {}).get("eligible", True)
                and any(int(v.get(str(int(r["mask_id"])), {}).get("pixels", 0)) >= int(self.config.data.min_mask_pixels)
                        for v in statistics["frames"].values())]
            rng.shuffle(records)
            limit = 1 if single_object else int(self.config.data.eval_max_objects)
            selection = {}
            for record in records:
                indices, details = select_object_views(scene["frames"], statistics, int(record["mask_id"]),
                    count=count, center_world=self._view_center(scene, record), rng=rng,
                    min_pixels=int(self.config.data.min_mask_pixels),
                    min_relative_area=float(self.config.data.min_view_relative_area),
                    anchor_pool=int(self.config.data.anchor_pool))
                if indices:
                    selection[int(record["mask_id"])] = (indices, details)
                if len(selection) >= limit:
                    break
            timing["selection_seconds"] = time.perf_counter() - started
            if not selection:
                failures.append(str(entry.scene_id))
                finish_attempt("no_views")
                continue
            indices = list(dict.fromkeys(i for selected, _ in selection.values() for i in selected))
            timing["view_indices"] = indices
            timing["object_mask_ids"] = list(selection)
            lookup = {int(f["view_index"]): f for f in scene["frames"]}
            frames = [lookup[i] for i in indices]
            if front3d or scene.get("subset") == "art" or self.config.data.use_pre_rendered_rgb:
                rgb_stats = dict(source="rerender" if front3d else "pre_rendered", requested=len(frames), hits=0,
                                 rendered=0,
                                 blender_started=False, render_seconds=0.0,
                                 total_seconds=0.0)
            else:
                started = time.perf_counter()
                rendered = self.rgb_cache.ensure(scene, frames)
                timing["rgb_seconds"] = time.perf_counter() - started
                for frame in frames:
                    frame["rgb"]["path"] = str(rendered[int(frame["view_index"])])
                    frame["rgb"]["storage"] = "stage3_material_recovery_cache"
                rgb_stats = dict(self.rgb_cache.last_stats)
            # The frozen DTT and the texture conditions consume the same RGB,
            # original instance masks, depth, and ordered camera observations.
            started = time.perf_counter()
            try:
                observation = dtt.sample(observation_step, scene_id=str(entry.scene_id),
                    scene_payload=scene, view_indices=indices, view_count=len(indices),
                    sample_rank=self.rank, build_targets=True, apply_boundary_filter=False,
                    _resample_attempt=64)
            except EmptyObservationError:
                timing["observation_seconds"] = time.perf_counter() - started
                failures.append(str(entry.scene_id))
                finish_attempt("empty_observation")
                continue
            timing["observation_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            sample = self.prepare_sample(observation, scene, step=observation_step,
                single_object=single_object, resample_attempt=attempt, front3d=front3d,
                object_mask_ids=set(selection),
                object_view_indices={mask:views for mask, (views, _) in selection.items()})
            timing["prepare_seconds"] = time.perf_counter() - started
            if sample is None:
                failures.append(str(entry.scene_id))
                finish_attempt("invalid_prepared_sample")
                continue
            for obj in sample.objects:
                obj.view_selection = selection[obj.mask_id][1]
            finish_attempt("accepted")
            preparation_timing = {name: sum(item[name] for item in attempt_timings)
                                  for name in timing_fields}
            preparation_timing.update(total_seconds=time.perf_counter()-preparation_started,
                                      attempt_count=len(attempt_timings), attempts=attempt_timings)
            sample.metadata.update(stage="shape_conditioned_texture_slat_stage3",
                target_frame_contract=TARGET_FRAME_CONTRACT,
                stage2_mesh_clip_epsilon=float(self.config.data.mesh_clip_epsilon),
                requested_view_count=count, sampling_purpose="evaluation" if evaluation else "train",
                front3d_probability=probability,
                view_selection={str(mask):details for mask, (_, details) in selection.items()},
                material_recovery=scene.get("material_recovery"),
                rgb_cache=rgb_stats, stage3_resample_attempt=attempt,
                rejected_scenes=failures, preparation_timing=preparation_timing)
            return sample
        raise RuntimeError(f"No eligible foreground object after {MAX_SAMPLE_ATTEMPTS} Stage3 scene draws: {failures}")


Stage3SceneSample = Stage1SceneSample

__all__ = ["MAX_SAMPLE_ATTEMPTS", "PreparedObject", "Stage3Dataset", "Stage3SceneSample", "TARGET_FRAME_CONTRACT"]
