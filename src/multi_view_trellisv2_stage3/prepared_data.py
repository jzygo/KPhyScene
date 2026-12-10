"""Deterministic, CPU-resident inputs shared by inline and separate preparation.

Only frozen observations and targets cross this boundary. Flow noise, time and
condition dropout belong to the trainer and are never serialized here.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch

from multi_view_trellisv2_common.front3d_training import Front3DTrainingSource, front3d_split_files

from .batching import build_raw_stage3_batch
from .config import ExperimentConfig, requires_blender_rgb, resolve_paths, training_subsets
from .dataset import Stage3Dataset
from .model import RawStage3Batch
from .targets import caches_from_config, get_or_encode_texture_target
from .trellis import load_shape_encoder, load_texture_encoder


PREPARED_CONTRACT = "stage3_prepared_batch_v1"
_CAMERA_FIELDS = ("intrinsic", "camera_from_local", "prefix_tokens", "visible", "image_size")
_CHECKPOINT_NAMES = ("dtt_checkpoint", "da3_checkpoint", "vecsetx_checkpoint", "dino_checkpoint",
                     "shape_encoder", "texture_encoder")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _seed(*parts: Any) -> int:
    return int(_digest([PREPARED_CONTRACT, *parts])[:16], 16) % (2**63 - 1)


@contextmanager
def isolated_rng(seed: int, device: torch.device | str) -> Iterator[None]:
    """Seed this job without advancing any training RNG, including on failure.

    ``torch.manual_seed`` would also seed *other* visible CUDA devices. Set the
    CPU generator and the explicitly forked CUDA device separately instead.
    Preparation is sequential within each process; this is not a thread-local
    RNG context and must not overlap a trainer running in another thread.
    """
    device = torch.device(device)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2**32 - 1))
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _file_identity(path: str | Path) -> dict[str, Any]:
    # Retain the requested path as well as its resolved target: replacing a
    # symlink must not silently keep using the previous target's identity.
    requested = Path(path).expanduser().absolute()
    resolved = requested.resolve()
    result: dict[str, Any] = {"path": str(requested), "resolved": str(resolved)}
    try:
        stat = requested.stat()
    except FileNotFoundError:
        return {**result, "missing": True}
    if requested.is_dir():
        return {**result, "kind": "directory", "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": stat.st_ctime_ns}
    if not requested.is_file():
        raise ValueError(f"expected a file dependency: {requested}")
    return {**result, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns}


def _dependency_valid(identity: dict[str, Any]) -> bool:
    try:
        return _file_identity(identity["path"]) == identity
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _checkpoint_identity(value: str | Path) -> dict[str, Any]:
    path = Path(value).expanduser()
    if path.is_dir():
        suffixes = {".json", ".yaml", ".yml", ".safetensors", ".pt", ".pth", ".bin"}
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in suffixes
                       and "__pycache__" not in p.parts)
        return {"path": str(path.resolve()), "files": [_file_identity(p) for p in files]}
    prefix = str(path)
    for suffix in (".json", ".safetensors"):
        if prefix.endswith(suffix):
            prefix = prefix[:-len(suffix)]
            break
    # TRELLIS accepts a common prefix or either component file.
    if path.suffix in {".json", ".safetensors"} or not path.is_file():
        component_files = [Path(prefix + suffix) for suffix in (".json", ".safetensors")]
        if any(p.exists() for p in component_files):
            return {"path": prefix, "files": [_file_identity(p) for p in component_files]}
    return {"path": str(path.absolute()), "files": [_file_identity(path)]}


def _checkpoint_complete(identity: dict[str, Any]) -> bool:
    return bool(identity["files"]) and not any(item.get("missing") for item in identity["files"])


def _da3_dependencies(checkpoint: str | Path) -> tuple[dict[str, Path], Path]:
    """Resolve the exact base weights and implementation used by the runner.

    A fine-tuned .pt is an overlay on a separately stored official checkpoint.
    Resolving it once with the runner's mmap-based helper avoids overlooking
    that base without loading models or repeatedly reading weights on hits.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    extra: dict[str, Path] = {}
    if checkpoint.is_file():
        from multi_view_trellisv2_common.da3 import _resolve_da3_checkpoint

        base, learned = _resolve_da3_checkpoint(checkpoint)
        del learned
        extra["da3_base_checkpoint"] = base
        checkpoint = base
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"DA3 checkpoint directory is missing: {checkpoint}")
    source_root = checkpoint.parent / "Depth-Anything-3" / "src"
    metadata_path = checkpoint / "finetune_metadata.json"
    if not source_root.is_dir() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        base = Path(metadata["base"]).expanduser().resolve()
        source_root = base.parent / "Depth-Anything-3" / "src"
        # This JSON is already included in the checkpoint directory identity;
        # it is not a standalone TRELLIS component/checkpoint prefix.
    package = source_root / "depth_anything_3"
    if not package.is_dir():
        # The runner falls back to an installed implementation when its
        # checkpoint has no adjacent source tree. Track that actual package,
        # rather than silently omitting code from the prepared fingerprint.
        spec = importlib.util.find_spec("depth_anything_3")
        locations = list(spec.submodule_search_locations or ()) if spec is not None else []
        if not locations:
            raise ValueError(f"cannot identify the DA3 implementation for {checkpoint}")
        package = Path(locations[0])
    return extra, package.resolve()


def _index_path(config: ExperimentConfig) -> Path:
    root = Path(config.paths.data_cache_dir or Path(config.paths.output_dir) / "cache/stage3_v1")
    return Path(config.data.scene_index) if config.data.scene_index else root / "scene_index.json"


def _ensure_index(config: ExperimentConfig) -> Path:
    from multi_view_trellisv2_common.scene_index import SceneIndex

    subsets = training_subsets(config.data.subsets)
    path = _index_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The trainer's ranks and preparation subprocesses can all arrive before
    # the index exists. Recheck *inside* the lock: otherwise several atomic
    # writes of the same content acquire different mtimes and fingerprints.
    # SceneIndex.build also validates existing root/subsets, raster contract
    # and manifest identities, exactly as Stage3Dataset.index does.
    with path.with_name(path.name + ".prepare.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if config.data.front3d_probability == 1.0:
            payload = dict(format="stage3_front3d_room_pool_v1",
                           render_root=config.paths.front3d_render_root,
                           scene_root=config.paths.front3d_scene_root,
                           scenes=Front3DTrainingSource(config.paths, rank=0).scene_ids)
            content = json.dumps(payload, sort_keys=True)
            if not path.is_file() or path.read_text() != content:
                path.write_text(content)
        else:
            SceneIndex.build(config.paths.staging_root, str(path), workers=max(1, config.data.workers),
                             subsets=subsets, require_views=64, require_depth=True, process_gen_only=True)
    return path


def _source_files(config: ExperimentConfig) -> list[Path]:
    source_root = Path(__file__).resolve().parents[1]
    roots = [source_root / name for name in (
        "multi_view_trellisv2_stage3", "multi_view_trellisv2_stage1", "multi_view_trellisv2_stage2",
        "multi_view_trellisv2_common", "depth_to_translation", "pipeline/artifacts",
        "pipeline/datasets")]
    trellis_root = Path(config.paths.trellis_root).expanduser()
    roots.append(trellis_root / "trellis2")
    da3_path = Path(config.paths.da3_checkpoint).expanduser()
    roots.append(da3_path.parent / "Depth-Anything-3/src/depth_anything_3")
    files = {p.resolve() for root in roots if root.is_dir() for p in root.rglob("*.py")}
    files.add(source_root.parent / "dataset/prepare_origin_datasets/blender_render_instances.py")
    return sorted(p for p in files if p.is_file())


def _cpu_tensor(value: torch.Tensor) -> torch.Tensor:
    # clone prevents cached views retaining a much larger backing storage and
    # creates a normal tensor when the source came from frozen inference.
    with torch.inference_mode(False):
        return value.detach().to(device="cpu").clone().contiguous()


def _compact(raw: RawStage3Batch) -> RawStage3Batch:
    return RawStage3Batch(
        target_coords=_cpu_tensor(raw.target_coords),
        shape_feats=_cpu_tensor(raw.shape_feats),
        texture_feats=_cpu_tensor(raw.texture_feats),
        visual_features=_cpu_tensor(raw.visual_features),
        visual_cameras={key: _cpu_tensor(value) for key, value in raw.visual_cameras.items()
                        if key in _CAMERA_FIELDS},
    )


@dataclass
class PreparedBatch:
    raw: RawStage3Batch
    metrics: dict[str, Any]
    # Dependencies are intentionally separate from metrics: never gather this
    # potentially large list through DDP just to log one training step.
    dependencies: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_device(self, device: torch.device | str) -> RawStage3Batch:
        def move(value: torch.Tensor) -> torch.Tensor:
            return value.to(device=device, non_blocking=True)

        return RawStage3Batch(
            target_coords=move(self.raw.target_coords), shape_feats=move(self.raw.shape_feats),
            texture_feats=move(self.raw.texture_feats), visual_features=move(self.raw.visual_features),
            visual_cameras={key: move(value) for key, value in self.raw.visual_cameras.items()},
        )


class _SceneDependencies:
    """Snapshot all source inputs *before* each attempt, including rejections."""

    def __init__(self, *, track_rgb: bool = False) -> None:
        self.track_rgb = track_rgb
        self.files: dict[str, dict[str, Any]] = {}
        self.scenes: list[str] = []
        self.complete = True

    def add(self, path: str | Path, *, required: bool = True) -> None:
        identity = _file_identity(path)
        if required and identity.get("missing"):
            raise FileNotFoundError(f"missing preparation dependency: {path}")
        previous = self.files.setdefault(identity["path"], identity)
        if previous != identity:
            self.complete = False  # An input changed while preparing the job.

    def scene(self, scene: dict[str, Any], manifest: Path | None = None) -> None:
        from .material_recovery import _read_glb, _read_mtl

        root_value = scene.get("_dtt_root")
        if not root_value or "objects" not in scene or "frames" not in scene:
            self.complete = False
            return
        root = Path(root_value)
        front3d = scene.get("subset") == "3DFRONT"
        art = scene.get("subset") == "art"
        if front3d:
            # The native reader removes its temporary PNGs at the next draw.
            # Cache validity depends on the permanent paired source files.
            render_room = Path(scene["source"]["render_room"])
            mesh_room = Path(scene["source"]["mesh_room"])
            self.add(render_room / "meta.json")
            self.add(render_room)
            self.add(mesh_room)
            metadata = json.loads((render_room / "meta.json").read_text())
            for location in metadata["locations"]:
                index = int(location["index"])
                for prefix, suffix in (("rerender", "webp"), ("semantic", "png"), ("depth", "exr")):
                    self.add(render_room / f"{prefix}_{index:04d}.{suffix}", required=False)
        elif art:
            for dependency in scene.get("source", {}).get("dependencies", ()):
                self.add(dependency)
            self.add(manifest or root / "cameras.json")
        else:
            self.add(manifest or root / "scene_result.json")
            self.add(root / "render/depth_metadata.json")
        self.scenes.append(str(root.resolve()))
        for frame in (() if front3d else scene["frames"]):
            # All masks affect view/object selection; all depths conservatively
            # cover every possible selected view and reject-path observation.
            for component in (("instance_id", "rgb") if self.track_rgb or art else ("instance_id",)):
                record = frame.get(component)
                if not isinstance(record, dict) or not record.get("path"):
                    self.complete = False
                else:
                    path = Path(record["path"])
                    self.add(path if path.is_absolute() else root / path)
            # Staged exports keep DTT's committed depth path; native art
            # rasters use the normalized manifest's explicit location.
            depth = Path(frame["depth"]["path"]) if art else Path("render/depth") / f"{int(frame['view_index']):04d}.png"
            self.add(depth if depth.is_absolute() else root / depth)
        for record in scene["objects"]:
            model = record.get("model")
            if not isinstance(model, dict) or not model.get("path"):
                if (front3d or art) and record.get("is_background", False):
                    continue
                self.complete = False
                continue
            original = Path((record.get("material_recovery") or {}).get("original_path") or model["path"])
            original = original if original.is_absolute() else root / original
            self.add(original)
            if art:
                for dependency in model.get("dependencies", ()):
                    self.add(dependency)
                if model.get("material_usda"):
                    from .art_materials import material_texture_paths

                    for dependency in material_texture_paths(Path(model["material_usda"])):
                        self.add(dependency)
                continue
            document, _, _ = _read_glb(original)
            source = Path(model.get("source_path", original))
            source = source if source.is_absolute() else root / source
            mtl_path = source.with_suffix(".mtl")
            # Absence matters: adding authored MTL later changes eligibility
            # and materials, even when the original GLB remains unchanged.
            self.add(mtl_path, required=False)
            mtl = _read_mtl(mtl_path)[0] if mtl_path.is_file() else {}
            for mesh in document.get("meshes", ()):
                material = mtl.get(mesh.get("name", ""), {})
                if "map_Pr" in material:
                    self.add(mtl_path.parent / material["map_Pr"])
            for image in document.get("images", ()):
                uri = image.get("uri")
                if uri and not uri.startswith("data:"):
                    self.add(original.parent / uri)


class BatchPreparer:
    """One sequential frozen-model owner; job rank is independent of its GPU."""

    def __init__(self, config: ExperimentConfig, device: torch.device | str, *,
                 dataset=None, shape_encoder=None, texture_encoder=None) -> None:
        self.config = resolve_paths(deepcopy(config))
        self.config.data.scene_index = None
        self.device = torch.device(device)
        self.dataset = dataset
        self.shape_encoder, self.texture_encoder = shape_encoder, texture_encoder
        self.initialized = False
        self.caches = caches_from_config(self.config)

    def close(self) -> None:
        if self.dataset is not None:
            self.dataset.close()

    def initialize(self) -> None:
        """Load frozen components without touching the caller's training RNG."""
        self._initialize()

    def _initialize(self) -> None:
        if self.initialized:
            return
        # Initialization has a separate stream and never consumes the first
        # job's seed. Preload every lazily initialized frozen component.
        with isolated_rng(_seed("frozen_initialization", self.config.train.seed), self.device):
            if self.dataset is None:
                self.dataset = Stage3Dataset(self.config, device=self.device)
            dtt = getattr(self.dataset, "dtt_dataset", None)
            if dtt is not None and callable(getattr(dtt, "_ensure_models", None)):
                dtt._ensure_models()
            provider = getattr(dtt, "geometry_provider", None)
            if provider is not None and hasattr(provider, "runner") and provider.runner is None:
                from multi_view_trellisv2_common.da3 import DepthAnything3Runner

                provider.runner = DepthAnything3Runner(
                    provider.checkpoint, self.device, provider.precision,
                    parameter_dtype=provider.parameter_dtype)
            # Access the property now, rather than from the first job.
            getattr(self.dataset, "center_predictor", None)
            if self.shape_encoder is None:
                self.shape_encoder = load_shape_encoder(self.config, device=self.device)
            if self.texture_encoder is None:
                self.texture_encoder = load_texture_encoder(self.config, device=self.device)
        self.initialized = True

    def prepare(self, step: int, rank: int) -> PreparedBatch:
        step, rank = int(step), int(rank)
        if step < 0 or rank < 0:
            raise ValueError("preparation step and rank must be nonnegative")
        init_started = time.perf_counter()
        self._initialize()
        init_seconds = time.perf_counter() - init_started
        dataset = self.dataset
        previous_rank = getattr(dataset, "rank", None)
        dataset.rank = rank
        if previous_rank != rank and hasattr(dataset, "_rgb_cache"):
            dataset._rgb_cache = None
        previous_local_rank = os.environ.get("LOCAL_RANK")

        try:
            os.environ["LOCAL_RANK"] = str(rank)
            with isolated_rng(_seed("observation", self.config.train.seed, step, rank, "train"), self.device):
                started = time.perf_counter()
                sample = dataset.sample(step)
                data_seconds = time.perf_counter() - started
                obj = sample.objects[step % len(sample.objects)]
                target_started = time.perf_counter()
                target, texture_hit, shape_hit = get_or_encode_texture_target(
                    self.caches, self.shape_encoder, self.texture_encoder,
                    sample, obj, self.config, device=self.device)
                target_seconds = time.perf_counter() - target_started
                raw = build_raw_stage3_batch(None, obj, target, device=self.device)
                raw = _compact(raw)
        finally:
            dataset.release_sample()
            if previous_local_rank is None:
                os.environ.pop("LOCAL_RANK", None)
            else:
                os.environ["LOCAL_RANK"] = previous_local_rank
        metrics = {
            "views": len(sample.view_indices),
            "condition_views": len(obj.image_tokens_by_view),
            "scene_id": str(sample.scene_id), "object_id": str(obj.object_id),
            "mask_id": int(obj.mask_id), "tokens": target.tokens,
            "material_policy": str(target.metadata.get("material_policy", "unknown")),
            "material_provenance": target.metadata.get("material_provenance"),
            "shape_cache_hit": bool(shape_hit), "texture_cache_hit": bool(texture_hit),
            "target_cache_key": target.key,
            "texture_cache_contract_version": target.metadata.get("cache_contract_version"),
            "data_seconds": data_seconds, "target_seconds": target_seconds,
            "preparation_init_seconds": init_seconds,
            "rgb_cache": deepcopy(sample.metadata.get("rgb_cache", {})),
            "stage3_resample_attempt": int(sample.metadata.get("stage3_resample_attempt", 0)),
            "rejected_scenes": list(sample.metadata.get("rejected_scenes", [])),
            "preparation_timing": deepcopy(sample.metadata.get("preparation_timing", {})),
            "source_dependencies_complete": False,
        }
        return PreparedBatch(raw, metrics)


class PreparedBatchCache:
    """Atomic job files; every read validates the source and frozen-model inputs."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = resolve_paths(deepcopy(config))
        self.index_path = _ensure_index(self.config)
        self.config.data.scene_index = str(self.index_path)
        self.checkpoint_paths = {name: Path(getattr(self.config.paths, name)) for name in _CHECKPOINT_NAMES}
        da3_extra, da3_source = _da3_dependencies(self.config.paths.da3_checkpoint)
        self.checkpoint_paths.update(da3_extra)
        self.checkpoints = {name: _checkpoint_identity(path) for name, path in self.checkpoint_paths.items()}
        self.source_files = sorted(set(_source_files(self.config)) | set(da3_source.rglob("*.py")))
        self.static_dependencies = [_file_identity(path) for path in self.source_files]
        self.static_dependencies.append(_file_identity(self.index_path))
        if self.config.data.front3d_probability > 0:
            self.static_dependencies.extend(
                _file_identity(path) for path in front3d_split_files(self.config.paths)
            )
        if self.config.data.front3d_probability < 1.0 and "process" in self.config.data.subsets:
            from multi_view_trellisv2_common.scene_index import PROCESS_TEST_SCENES

            self.static_dependencies.append(_file_identity(PROCESS_TEST_SCENES))
        data = self.config.to_dict()
        # Device IDs and training schedule do not change frozen observations.
        # CPU/GPU rendering does change the denoiser and remains in the key.
        render = {}
        if requires_blender_rgb(self.config):
            blender = shutil.which(self.config.render.blender_executable) or self.config.render.blender_executable
            self.static_dependencies.append(_file_identity(blender))
            render = {key: value for key, value in data["render"].items()
                      if key not in {"gpu_devices", "threads", "timeout_seconds"}}
            render["compute_device"] = "cpu" if str(self.config.render.gpu_devices).lower() == "cpu" else "gpu"
        versions = {}
        for package in ("torch", "numpy", "scipy", "Pillow", "trimesh", "transformers", "spconv-cu120", "flash-attn"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        signature = {
            "contract": PREPARED_CONTRACT, "data": data["data"], "model": data["model"],
            "seed": self.config.train.seed, "precision": self.config.train.precision,
            "staging_root": str(Path(self.config.paths.staging_root).resolve()),
            "front3d_roots": [self.config.paths.front3d_render_root, self.config.paths.front3d_scene_root],
            "render": render, "checkpoints": self.checkpoints,
            "source": [[str(path), hashlib.sha256(path.read_bytes()).hexdigest()] for path in self.source_files],
            "static_dependencies": self.static_dependencies, "versions": versions,
            "scene_index_sha256": hashlib.sha256(self.index_path.read_bytes()).hexdigest(),
        }
        self.fingerprint = _digest(signature)
        preparation = getattr(self.config, "preparation", None)
        configured_root = getattr(preparation, "cache_dir", None)
        root = Path(configured_root) if configured_root else Path(self.config.paths.data_cache_dir) / "prepared"
        self.root = root.expanduser() / self.fingerprint

    def path(self, step: int, rank: int) -> Path:
        if int(step) < 0 or int(rank) < 0:
            raise ValueError("preparation step and rank must be nonnegative")
        return self.root / f"rank_{int(rank):05d}" / f"step_{int(step):09d}.pt"

    def _static_valid(self) -> bool:
        if not all(_dependency_valid(item) for item in self.static_dependencies):
            return False
        return all(_checkpoint_complete(identity)
                   and _checkpoint_identity(self.checkpoint_paths[name]) == identity
                   for name, identity in self.checkpoints.items())

    @staticmethod
    def _validate_raw(raw: RawStage3Batch) -> None:
        if raw.noise is not None or raw.timestep is not None or raw.prepared is not None:
            raise ValueError("prepared cache cannot contain training random values or flow state")
        tensors = [raw.target_coords, raw.shape_feats, raw.texture_feats, raw.visual_features,
                   *raw.visual_cameras.values()]
        if any(not torch.is_tensor(x) or x.device.type != "cpu" or x.requires_grad for x in tensors):
            raise ValueError("prepared inputs must be detached CPU tensors")
        if raw.target_coords.ndim != 2 or raw.target_coords.shape[1] != 3 \
                or raw.target_coords.dtype not in (torch.int32, torch.int64):
            raise ValueError("prepared sparse coordinates must be integer [N,3]")
        if raw.shape_feats.shape != (len(raw.target_coords), 32) or raw.texture_feats.shape != raw.shape_feats.shape:
            raise ValueError("prepared shape and texture targets must be [N,32]")
        if not len(raw.target_coords) or raw.visual_features.ndim != 4:
            raise ValueError("prepared batch must contain target and [V,H,W,D] image features")
        if any(key not in raw.visual_cameras for key in ("intrinsic", "camera_from_local", "prefix_tokens")):
            raise ValueError("prepared camera evidence is incomplete")
        if any(x.is_floating_point() and not bool(torch.isfinite(x).all()) for x in tensors):
            raise ValueError("prepared tensors contain nonfinite values")

    def load(self, step: int, rank: int) -> PreparedBatch | None:
        path = self.path(step, rank)
        if not path.is_file() or not self._static_valid():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("fingerprint") != self.fingerprint or payload.get("step") != int(step) \
                    or payload.get("rank") != int(rank):
                return None
            dependencies = payload["dependencies"]
            metrics = payload["metrics"]
            if not dependencies or not metrics.get("source_dependencies_complete") \
                    or not all(_dependency_valid(item) for item in dependencies):
                return None
            raw = RawStage3Batch(**payload["raw"])
            self._validate_raw(raw)
            return PreparedBatch(raw, metrics, dependencies)
        except (OSError, EOFError, RuntimeError, ValueError, TypeError, KeyError, AttributeError,
                pickle.UnpicklingError):
            return None

    def save(self, step: int, rank: int, batch: PreparedBatch) -> Path:
        self._validate_raw(batch.raw)
        if not batch.dependencies or not batch.metrics.get("source_dependencies_complete"):
            raise ValueError("refusing to cache a prepared batch with unknown source dependencies")
        if not self._static_valid():
            raise ValueError("preparation code, index or checkpoints changed; recreate the preparation service")
        if not all(_dependency_valid(item) for item in batch.dependencies):
            raise ValueError("source inputs changed during preparation; refusing stale prepared batch")
        path = self.path(step, rank)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": self.fingerprint, "step": int(step), "rank": int(rank),
            "raw": {"target_coords": batch.raw.target_coords, "shape_feats": batch.raw.shape_feats,
                    "texture_feats": batch.raw.texture_feats, "visual_features": batch.raw.visual_features,
                    "visual_cameras": batch.raw.visual_cameras},
            "metrics": batch.metrics, "dependencies": batch.dependencies,
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".prepared-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(payload, handle)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    def discard(self, step: int, rank: int) -> None:
        self.path(step, rank).unlink(missing_ok=True)


__all__ = ["BatchPreparer", "PreparedBatch", "PreparedBatchCache", "PREPARED_CONTRACT", "isolated_rng"]
