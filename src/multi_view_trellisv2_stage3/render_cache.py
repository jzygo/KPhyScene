"""On-demand complete-room RGB cache, independent of source dataset files.

Call ``ensure(material_cache.prepare_scene(scene), selected_frames)`` before
loading image conditions. A Blender process imports one room, renders only the
missing selected views with persistent Cycles data, then exits to release VRAM.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence

from PIL import Image

RGB_CACHE_CONTRACT = "stage3_complete_room_rgb_v1"


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _file_identity(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@contextmanager
def _file_lock(path: Path, timeout: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for RGB cache lock: {path}")
                time.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _matrix(value, rows: int, cols: int, label: str) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError(f"invalid {label}")
    result = [[float(x) for x in row] for row in value]
    if any(len(row) != cols or not all(math.isfinite(x) for x in row) for row in result):
        raise ValueError(f"invalid {label}")
    return result


def _camera(frame: dict) -> dict:
    camera = frame["camera"]
    if camera.get("projection", "perspective") != "perspective":
        raise ValueError("RGB cache supports perspective cameras only")
    axes = camera.get("camera_axes", {"view": "-Z", "up": "+Y", "right": "+X"})
    if axes != {"view": "-Z", "up": "+Y", "right": "+X"}:
        raise ValueError(f"expected recorded Blender camera axes, got {axes}")
    resolution = [int(x) for x in camera["resolution"]]
    if len(resolution) != 2 or min(resolution) <= 0:
        raise ValueError("invalid camera resolution")
    intrinsic = _matrix(camera["intrinsic"], 3, 3, "camera intrinsic")
    if intrinsic[0][0] <= 0 or intrinsic[1][1] <= 0 or abs(intrinsic[0][1]) > 1e-8:
        raise ValueError("camera must have positive focal lengths and zero skew")
    clip = [float(x) for x in camera.get("clip", [0.02, 1000.0])]
    if len(clip) != 2 or not 0 < clip[0] < clip[1] or not all(math.isfinite(x) for x in clip):
        raise ValueError("invalid camera clipping range")
    return {"projection": "perspective", "resolution": resolution, "intrinsic": intrinsic,
            "camera_to_world": _matrix(camera["camera_to_world"], 4, 4, "camera_to_world"),
            "camera_axes": axes, "clip": clip}


def _recorded_settings(scene: dict, frame: dict) -> dict:
    rgb = frame.get("rgb") or {}
    return copy.deepcopy(rgb.get("render_settings") or scene.get("render_settings")
                         or (scene.get("reuse") or {}).get("source_render_settings") or {})


class RGBRenderCache:
    def __init__(self, cache_dir: str | Path, *, blender_executable: str | Path,
                 gpu_devices: str | None = None, timeout_seconds: float = 600,
                 samples: int | None = None, backend: str | None = None,
                 threads: int = 8):
        self.root = Path(cache_dir).expanduser().resolve()
        found = shutil.which(str(blender_executable))
        self.blender_executable = str(Path(found or blender_executable).expanduser().resolve())
        self.gpu_devices = None if gpu_devices is None else str(gpu_devices)
        self.timeout_seconds = float(timeout_seconds)
        self.samples = None if samples is None else int(samples)
        self.backend = backend
        self.threads = int(threads)
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("RGB render timeout must be finite and positive")
        if self.samples is not None and self.samples < 1:
            raise ValueError("RGB samples override must be positive")
        if backend not in (None, "cycles", "eevee"):
            raise ValueError("RGB backend must be cycles or eevee")
        if self.threads < 1:
            raise ValueError("RGB render threads must be positive")
        self.worker_path = Path(__file__).with_name("render_worker.py")
        self.legacy_path = Path(__file__).resolve().parents[2] / "dataset/prepare_origin_datasets/blender_render_instances.py"
        self.implementation = {"contract": RGB_CACHE_CONTRACT,
            "cache_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "worker_sha256": hashlib.sha256(self.worker_path.read_bytes()).hexdigest(),
            "renderer_sha256": hashlib.sha256(self.legacy_path.read_bytes()).hexdigest(),
            "blender": _file_identity(self.blender_executable)}
        self.last_stats: dict[str, Any] = {}

    def _scene_contract(self, scene: dict) -> dict:
        recovery = scene.get("material_recovery") or {}
        if not recovery.get("key") or not recovery.get("policy"):
            raise ValueError("RGB cache requires MaterialAssetCache.prepare_scene output")
        objects = []
        for obj in scene["objects"]:
            objects.append({"object_id": obj.get("object_id"), "mask_id": int(obj["mask_id"]),
                "category": obj.get("category"), "model": _file_identity(obj["model"]["path"]),
                "world_from_model": _matrix(obj["world_from_model"], 4, 4, "world_from_model"),
                "material_recovery": obj.get("material_recovery")})
        if not objects:
            raise ValueError("RGB cache cannot render a scene without objects")
        return {"implementation": self.implementation, "objects": objects,
                "material_recovery": recovery, "lighting_recipe": "legacy_complete_room_v1"}

    def _frame_contract(self, scene: dict, frame: dict, scene_key: str) -> dict:
        settings = _recorded_settings(scene, frame)
        profile = settings.get("profile", "fast")
        if profile not in ("fast", "quality"):
            raise ValueError(f"unsupported render profile: {profile}")
        backend = self.backend or ("cycles" if settings.get("engine") == "CYCLES" or profile == "quality"
                                   else settings.get("fast_backend") or "cycles")
        if backend not in ("cycles", "eevee"):
            raise ValueError(f"unsupported render backend: {backend}")
        exposure = (frame.get("camera") or {}).get("exposure") or frame.get("exposure") or {}
        effective_exposure = float(exposure.get("effective_exposure", settings.get("exposure", -0.35)))
        if not math.isfinite(effective_exposure):
            raise ValueError("nonfinite RGB exposure")
        # Recorded machine identifiers do not change image semantics. All actual
        # settings are retained; the worker rejects unsupported engines below.
        for field in ("cycles_devices", "cuda_visible_devices"):
            settings.pop(field, None)
        settings.update(profile=profile, fast_backend=backend,
                        samples=self.samples or int(settings.get("samples") or (64 if profile == "quality" else 16)),
                        exposure=effective_exposure,
                        sampling_seed=int(settings.get("sampling_seed", (scene.get("scene") or {}).get("camera_random_seed", 3407))))
        settings["compute_device"] = "CPU" if self.gpu_devices == "cpu" else "GPU"
        if self.gpu_devices == "cpu":
            settings["denoiser"] = "OPENIMAGEDENOISE"
        lighting = (frame.get("rgb") or {}).get("lighting_settings") or scene.get("lighting_settings") or (scene.get("reuse") or {}).get("source_lighting_settings") or {}
        return {"scene_key": scene_key, "view_index": int(frame["view_index"]),
                "camera": _camera(frame), "render_settings": settings,
                "lighting_settings": copy.deepcopy(lighting), "exposure_policy": "replay_recorded_effective_v1"}

    @staticmethod
    def _valid(path: Path, key: str, resolution: Sequence[int]) -> bool:
        try:
            metadata = json.loads((path.parent / "metadata.json").read_text())
            if metadata.get("key") != key or metadata.get("contract") != RGB_CACHE_CONTRACT:
                return False
            if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["png_sha256"]:
                return False
            with Image.open(path) as image:
                if image.format != "PNG" or image.mode != "RGB" or list(image.size) != list(resolution):
                    return False
                image.verify()
            return True
        except (OSError, ValueError, KeyError, SyntaxError):
            return False

    def ensure(self, scene: dict, frames: Sequence[dict]) -> dict[int, Path]:
        """Return selected view-index -> RGB path, without changing either input."""
        started = time.monotonic()
        if not frames:
            self.last_stats = {"requested": 0, "hits": 0, "rendered": 0, "blender_started": False,
                               "render_seconds": 0.0, "total_seconds": 0.0}
            return {}
        scene_contract = self._scene_contract(scene)
        scene_key = _digest(scene_contract)
        requests = {}
        for frame in frames:
            contract = self._frame_contract(scene, frame, scene_key)
            view = contract["view_index"]
            key = _digest(contract)
            if view in requests and requests[view][0] != key:
                raise ValueError(f"conflicting cameras/settings for RGB view {view}")
            requests[view] = (key, contract, self.root / scene_key[:2] / scene_key / key / "rgb.png")
        missing = lambda: {view: item for view, item in requests.items()
                           if not self._valid(item[2], item[0], item[1]["camera"]["resolution"])}
        count = len(missing())
        self.last_stats = {"scene_key": scene_key, "requested": len(requests), "hits": len(requests) - count,
                           "rendered": 0, "blender_started": False, "render_seconds": 0.0}
        if not count:
            self.last_stats["total_seconds"] = time.monotonic() - started
            return {view: item[2] for view, item in requests.items()}
        scene_dir = self.root / scene_key[:2] / scene_key
        scene_dir.mkdir(parents=True, exist_ok=True)
        # Lock survives writer crashes and is shared by all local/DDP processes.
        with _file_lock(self.root / "_locks" / f"scene-{scene_key}.lock", self.timeout_seconds):
            needed = missing()
            if needed:
                with tempfile.TemporaryDirectory(prefix=".render-", dir=scene_dir) as temporary:
                    batch = Path(temporary)
                    manifest = {"objects": copy.deepcopy(scene["objects"])}
                    manifest_path = batch / "scene.json"
                    manifest_path.write_text(json.dumps(manifest))
                    payload = {"contract": RGB_CACHE_CONTRACT, "scene_key": scene_key,
                               "scene_manifest": str(manifest_path), "legacy_renderer": str(self.legacy_path),
                               "device": "CPU" if self.gpu_devices == "cpu" else "GPU",
                               "threads": self.threads, "frames": []}
                    for view, (key, contract, _) in needed.items():
                        output = batch / key
                        output.mkdir()
                        payload["frames"].append({**contract, "key": key, "output_path": str(output / "rgb.png")})
                    request_path = batch / "request.json"
                    request_path.write_text(json.dumps(payload))
                    # Rank processes sharing a renderer device must not each
                    # load a complete scene into that GPU at the same time.
                    devices = self.gpu_devices if self.gpu_devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "all-visible")
                    device_ids = sorted(set((devices or "all-visible").split(",")))
                    with ExitStack() as locks:
                        for device in device_ids:
                            locks.enter_context(_file_lock(self.root / ".gpu_locks" / f"device-{_digest(device)}.lock", self.timeout_seconds))
                        render_started = time.monotonic()
                        self._run_worker(request_path, batch / "blender.log")
                        self.last_stats["render_seconds"] = time.monotonic() - render_started
                    for view, (key, contract, destination) in needed.items():
                        source_dir = batch / key
                        source = source_dir / "rgb.png"
                        with Image.open(source) as image:
                            image.load()
                            if image.format != "PNG" or image.mode != "RGB" or list(image.size) != contract["camera"]["resolution"]:
                                raise RuntimeError(f"renderer returned invalid RGB for view {view}")
                        metadata = {"key": key, "contract": RGB_CACHE_CONTRACT, "request": contract,
                                    "png_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
                        worker_metadata = source_dir / "render.json"
                        if worker_metadata.exists():
                            metadata["render"] = json.loads(worker_metadata.read_text())
                        (source_dir / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))
                        if destination.parent.exists():
                            shutil.rmtree(destination.parent)  # only corrupt cache entries, under scene lock
                        os.replace(source_dir, destination.parent)
                    self.last_stats.update(rendered=len(needed), blender_started=True)
            self.last_stats["hits"] = len(requests) - self.last_stats["rendered"]
        self.last_stats["total_seconds"] = time.monotonic() - started
        return {view: item[2] for view, item in requests.items()}

    def _run_worker(self, request_path: Path, log_path: Path) -> None:
        command = [self.blender_executable, "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(self.worker_path), "--", "--request", str(request_path)]
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.gpu_devices is not None:
            environment["CUDA_VISIBLE_DEVICES"] = "" if self.gpu_devices == "cpu" else self.gpu_devices
        if self.gpu_devices != "cpu":
            devices = [value.strip() for value in environment.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
            if len(devices) != 1:
                raise ValueError("RGB renderer requires one explicit GPU; the dataset must map its rank to a physical GPU before rendering")
        try:
            with log_path.open("wb") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                        timeout=self.timeout_seconds, check=False)
            if result.returncode:
                raise RuntimeError(f"Blender exited with status {result.returncode}")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            # Failed staging dirs are removed, so retain their diagnostics outside
            # the temporary batch without ever modifying the dataset.
            failure_dir = self.root / "failures"
            failure_dir.mkdir(exist_ok=True)
            failure = failure_dir / f"{request_path.parent.name}-{time.time_ns()}.log"
            if log_path.exists():
                shutil.copyfile(log_path, failure)
            raise RuntimeError(f"RGB cache render failed; log: {failure}") from exc
