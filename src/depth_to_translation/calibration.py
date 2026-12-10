"""Offline DA3/GT scale statistics for depth-to-translation diagnostics.

Training and observation inference calibrate point clouds with the shared
scale/translation provider. This command only diagnoses raw depth ratios;
its JSON is not used for observation calibration or target construction.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

if __package__ in {None, ""}:
    _SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))
    from depth_to_translation.config import DepthToTranslationConfig
else:
    from .config import DepthToTranslationConfig


FORMAT = "depth_to_translation_da3_gt_scale_v1"


def load_da3_gt_scale(path: str | Path | None, subsets: Iterable[str]) -> dict[str, float]:
    """Load legacy aggregate statistics for diagnostics/compatibility."""
    if path is None:
        raise RuntimeError(
            "DA3/GT calibration path is unset. Run "
            "python -m depth_to_translation.calibration --scenes 5000 first."
        )
    calibration_path = Path(path).expanduser()
    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"DA3/GT calibration is missing: {calibration_path}. Run "
            "python -m depth_to_translation.calibration --scenes 5000 first."
        )
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT:
        raise ValueError(f"Unsupported DA3/GT calibration format in {calibration_path}")
    values = {"global": float(payload["global"]["rho_da3_over_gt"])}
    for subset in subsets:
        item = payload.get("subsets", {}).get(str(subset))
        values[str(subset)] = float(item["rho_da3_over_gt"]) if item else values["global"]
        for view_count, view_item in (item or {}).get("view_counts", {}).items():
            values[f"{subset}:{int(view_count)}"] = float(view_item["rho_da3_over_gt"])
    for view_count, view_item in payload.get("global", {}).get("view_counts", {}).items():
        values[f"global:{int(view_count)}"] = float(view_item["rho_da3_over_gt"])
    if any(not np.isfinite(value) or value <= 0.0 for value in values.values()):
        raise ValueError(f"DA3/GT calibration contains invalid scale values: {values}")
    return values


def _scene_summary(log_ratios: list[float]) -> dict[str, float | int]:
    values = np.asarray(log_ratios, dtype=np.float64)
    median = float(np.median(values))
    return {
        "scene_count": int(values.size),
        "log_rho_median": median,
        "rho_da3_over_gt": float(np.exp(median)),
        "log_rho_mad": float(np.median(np.abs(values - median))),
        "rho_q10": float(np.exp(np.quantile(values, 0.10))),
        "rho_q90": float(np.exp(np.quantile(values, 0.90))),
    }


def _resize(array: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))[None, None]
    return F.interpolate(tensor, size=size, mode="nearest")[0, 0]


_CALIBRATION_WORKER_CONFIG: DepthToTranslationConfig | None = None
_CALIBRATION_WORKER_RUNNER: Any | None = None
_CALIBRATION_WORKER_DEVICE: torch.device | None = None


def _parse_gpu_ids(value: str | Iterable[int] | None) -> tuple[int, ...] | None:
    """Parse physical GPU ids from ``--gpus 0,1,2`` or an integer iterable."""
    if value is None:
        return None
    if isinstance(value, str):
        raw_ids = [item.strip() for item in value.split(",") if item.strip()]
    else:
        raw_ids = [str(item).strip() for item in value]
    if not raw_ids or any(not item.isdigit() for item in raw_ids):
        raise ValueError("--gpus must be a comma-separated list such as 0,1,2")
    gpu_ids = tuple(int(item) for item in raw_ids)
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpus cannot contain duplicate GPU ids")
    return gpu_ids


def _configure_gpus(gpu_ids: tuple[int, ...] | None) -> None:
    """Expose requested physical GPUs before CUDA contexts are created."""
    if not gpu_ids:
        return
    if torch.cuda.is_initialized():
        raise RuntimeError("--gpus must be configured before CUDA is initialized")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in gpu_ids)
    if not torch.cuda.is_available():
        raise RuntimeError("--gpus was provided, but CUDA is not available")
    visible_count = torch.cuda.device_count()
    if visible_count < len(gpu_ids):
        raise RuntimeError(
            f"Requested GPUs {gpu_ids}, but only {visible_count} of them are visible"
        )


def _resolve_device(
    config: DepthToTranslationConfig,
    *,
    local_cuda_index: int | None = None,
) -> torch.device:
    """Resolve a device; local CUDA indices are relative to CUDA_VISIBLE_DEVICES."""
    if local_cuda_index is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA worker was requested, but CUDA is not available")
        device = torch.device("cuda", local_cuda_index)
    else:
        device = torch.device(
            config.device
            if config.device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    return device


def _calibrate_scene(
    config: DepthToTranslationConfig,
    entry: Any,
    runner: Any,
    device: torch.device,
    attempt_number: int,
) -> dict[int, float]:
    """Run all view buckets for one scene on one already-loaded DA3 runner."""
    from .data import _FrameSource, _normalize_background_registry, select_scene_views
    from multi_view_trellisv2_common.scene_io import read_scene_manifest
    from multi_view_trellisv2_common.coordinate_adapter import compile_camera_intrinsics, compile_first_camera_targets

    scene = read_scene_manifest(entry.path, encoding="utf-8",
                                cache_root=Path(config.output_dir) / "art_cache")
    scene["_dtt_root"] = entry.path
    source = _FrameSource(Path(entry.path))
    registry = _normalize_background_registry(scene["objects"])
    foreground_ids = tuple(int(item["mask_id"]) for item in registry if not item["is_background"])
    view_buckets = tuple(int(value) for value in config.view_buckets)
    scene_values: dict[int, float] = {}
    for view_count in view_buckets:
        selected = select_scene_views(
            config,
            scene,
            view_count,
            int(config.seed) + attempt_number * 1009 + view_count,
        )
        bundles = [
            (source.load_rgb(frame), source.load_instance_id(frame), source.load_metric_depth(frame))
            for frame in selected
        ]
        rgb = (
            torch.from_numpy(np.stack([bundle[0] for bundle in bundles]))
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .to(device)
        )
        _, _, cameras = compile_first_camera_targets(selected, str(scene["subset"]))
        intrinsics = compile_camera_intrinsics(selected, tuple(rgb.shape[-2:]))
        intrinsics[:, :2, 2] -= 0.5
        with torch.inference_mode():
            da3_depth, _, _ = runner.infer(
                rgb,
                extrinsics=torch.as_tensor(cameras, device=device, dtype=torch.float32),
                intrinsics=torch.as_tensor(intrinsics, device=device, dtype=torch.float32),
            )
        logs_per_view: list[np.ndarray] = []
        for predicted, (_, mask, truth_depth) in zip(da3_depth.float().cpu(), bundles):
            foreground = (
                np.isin(mask, foreground_ids)
                if foreground_ids
                else np.ones(mask.shape, dtype=bool)
            )
            resized_mask = _resize(foreground.astype(np.float32), tuple(predicted.shape)) > 0.5
            resized_truth = _resize(truth_depth, tuple(predicted.shape))
            valid = (
                resized_mask
                & torch.isfinite(resized_truth)
                & (resized_truth > 1e-5)
                & torch.isfinite(predicted)
                & (predicted > 1e-5)
            )
            if int(valid.sum()) >= 32:
                logs = torch.log(predicted[valid] / resized_truth[valid]).numpy()
                logs = logs[np.isfinite(logs)]
                if logs.size:
                    logs_per_view.append(logs)
        if not logs_per_view:
            raise RuntimeError(f"too few valid foreground pixels for view bucket {view_count}")
        logs = np.concatenate(logs_per_view)
        # Remove only catastrophic invalid ratios; the scene median is
        # the robust estimator and remains sensitive to ordinary DA3 bias.
        scene_values[view_count] = float(np.median(np.clip(logs, -5.0, 5.0)))
    return scene_values


def _calibration_result(
    config: DepthToTranslationConfig,
    entry: Any,
    runner: Any,
    device: torch.device,
    attempt_number: int,
) -> dict[str, Any]:
    """Convert one scene's exception into a result the parent can report."""
    try:
        values = _calibrate_scene(config, entry, runner, device, attempt_number)
        return {
            "attempt": attempt_number,
            "scene_id": entry.scene_id,
            "subset": entry.subset,
            "values": values,
            "error": None,
        }
    except Exception as exc:
        return {
            "attempt": attempt_number,
            "scene_id": entry.scene_id,
            "subset": entry.subset,
            "values": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

def _calibration_worker_init(config_payload: dict[str, Any], worker_count: int) -> None:
    """Load one DA3 model per worker and bind it to one visible GPU."""
    global _CALIBRATION_WORKER_CONFIG, _CALIBRATION_WORKER_RUNNER, _CALIBRATION_WORKER_DEVICE
    identity = mp.current_process()._identity
    worker_index = int(identity[0] - 1) if identity else 0
    if worker_index >= worker_count:
        raise RuntimeError(f"Invalid calibration worker index {worker_index} for {worker_count} GPUs")
    config = DepthToTranslationConfig.from_dict(config_payload)
    torch.set_num_threads(1)
    device = _resolve_device(config, local_cuda_index=worker_index)
    from multi_view_trellisv2_common.da3 import DepthAnything3Runner

    _CALIBRATION_WORKER_CONFIG = config
    _CALIBRATION_WORKER_DEVICE = device
    _CALIBRATION_WORKER_RUNNER = DepthAnything3Runner(
        config.da3_checkpoint,
        device,
        config.precision,
        parameter_dtype=config.frozen_precision,
    )


def _calibration_worker_task(task: tuple[int, Any]) -> dict[str, Any]:
    """Evaluate one scene in a pool worker."""
    if (
        _CALIBRATION_WORKER_CONFIG is None
        or _CALIBRATION_WORKER_RUNNER is None
        or _CALIBRATION_WORKER_DEVICE is None
    ):
        raise RuntimeError("Calibration worker was not initialized")
    attempt_number, entry = task
    return _calibration_result(
        _CALIBRATION_WORKER_CONFIG,
        entry,
        _CALIBRATION_WORKER_RUNNER,
        _CALIBRATION_WORKER_DEVICE,
        attempt_number,
    )


def calibrate(
    config: DepthToTranslationConfig,
    *,
    scene_count: int = 5000,
    seed: int | None = None,
    gpus: str | Iterable[int] | None = None,
) -> dict[str, Any]:
    """Compute calibration statistics, optionally across multiple GPUs.

    ``gpus=(0, 1, 2)`` is the programmatic equivalent of ``--gpus 0,1,2``.
    Each GPU gets one spawned process and one DA3 runner.  The parent owns
    aggregation and the single global progress bar; workers pull scenes
    dynamically so slow or invalid scenes do not leave a GPU idle.
    """
    scene_count = int(scene_count)
    if scene_count < 1:
        raise ValueError("scene_count must be positive")
    gpu_ids = _parse_gpu_ids(gpus)
    _configure_gpus(gpu_ids)
    from .data import SceneIndex

    index = SceneIndex.build(
        config.dataset_root,
        config.index_path,
        workers=config.scene_scan_workers,
        subsets=config.subsets,
        require_views=config.min_views,
    )
    if len(index.scenes) < scene_count:
        raise RuntimeError(
            f"Requested {scene_count} scenes, but only {len(index.scenes)} complete scenes are available"
        )
    rng = random.Random(config.seed if seed is None else int(seed))
    candidates = list(index.scenes)
    rng.shuffle(candidates)

    if gpu_ids and config.device.lower().startswith("cpu"):
        raise ValueError("--gpus cannot be combined with a CPU device")
    device: torch.device | None = None
    if not gpu_ids or len(gpu_ids) == 1:
        device = _resolve_device(config, local_cuda_index=0) if gpu_ids else _resolve_device(config)

    successful: list[dict[str, Any]] = []
    attempted = 0
    skipped = 0
    progress_desc = "calibration" if not gpu_ids else f"calibration ({len(gpu_ids)} GPU(s))"

    def consume(result: dict[str, Any], progress: Any) -> None:
        nonlocal attempted, skipped
        attempted += 1
        if result["error"] is not None:
            skipped += 1
            tqdm.write(f"skip {result['scene_id']}: {result['error']}")
        else:
            successful.append(result)
            progress.update(1)
        progress.set_postfix(attempted=attempted, skipped=skipped, refresh=False)

    with tqdm(
        total=scene_count,
        desc=progress_desc,
        unit="scene",
        dynamic_ncols=True,
    ) as progress:
        if gpu_ids and len(gpu_ids) > 1:
            context = mp.get_context("spawn")
            with context.Pool(
                processes=len(gpu_ids),
                initializer=_calibration_worker_init,
                initargs=(config.to_dict(), len(gpu_ids)),
            ) as pool:
                tasks = ((attempt_number, entry) for attempt_number, entry in enumerate(candidates, 1))
                for result in pool.imap_unordered(_calibration_worker_task, tasks, chunksize=1):
                    consume(result, progress)
                    if len(successful) >= scene_count:
                        break
        else:
            from multi_view_trellisv2_common.da3 import DepthAnything3Runner

            assert device is not None
            runner = DepthAnything3Runner(
                config.da3_checkpoint,
                device,
                config.precision,
                parameter_dtype=config.frozen_precision,
            )
            for attempt_number, entry in enumerate(candidates, 1):
                consume(
                    _calibration_result(config, entry, runner, device, attempt_number),
                    progress,
                )
                if len(successful) >= scene_count:
                    break

    successful.sort(key=lambda result: int(result["attempt"]))
    used_scene_ids = [str(result["scene_id"]) for result in successful]
    used = len(used_scene_ids)
    if used != scene_count:
        raise RuntimeError(
            f"Only {used}/{scene_count} scenes produced valid calibration statistics after {attempted} attempts"
        )
    view_buckets = tuple(int(value) for value in config.view_buckets)
    per_subset: dict[str, dict[int, list[float]]] = {
        str(subset): {count: [] for count in view_buckets} for subset in config.subsets
    }
    global_by_count: dict[int, list[float]] = {count: [] for count in view_buckets}
    for result in successful:
        for view_count, value in result["values"].items():
            per_subset.setdefault(str(result["subset"]), {}).setdefault(view_count, []).append(value)
            global_by_count[view_count].append(value)

    subset_payload: dict[str, Any] = {}
    for subset, by_count in per_subset.items():
        pooled = [value for values in by_count.values() for value in values]
        if pooled:
            subset_payload[subset] = {
                **_scene_summary(pooled),
                "view_counts": {str(count): _scene_summary(values) for count, values in by_count.items() if values},
            }
    all_values = [value for values in global_by_count.values() for value in values]
    payload = {
        "format": FORMAT,
        "scene_count_requested": scene_count,
        "scene_count_used": used,
        "view_buckets": list(view_buckets),
        "attempted_scene_count": attempted,
        "seed": int(config.seed if seed is None else seed),
        "subsets": subset_payload,
        "global": {**_scene_summary(all_values), "view_counts": {str(count): _scene_summary(values) for count, values in global_by_count.items()}},
        "scene_ids_sha256": __import__("hashlib").sha256("\n".join(used_scene_ids).encode("utf-8")).hexdigest(),
    }
    output = Path(config.da3_gt_scale_stats_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate DA3 depth scale against GT over complete scenes")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--scenes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--output", default=None, help="Calibration JSON path")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--gpus",
        default=None,
        help="Physical GPU ids, comma separated; for example --gpus 0,1,2",
    )
    args = parser.parse_args()
    import yaml
    values = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    config = DepthToTranslationConfig.from_dict(values)
    if args.dataset_root is not None:
        config.dataset_root = args.dataset_root
    if args.output is not None:
        config.da3_gt_scale_stats_path = args.output
    if args.device is not None:
        config.device = args.device
    config.__post_init__()
    calibrate(
        config,
        scene_count=args.scenes or config.calibration_scene_count,
        seed=args.seed,
        gpus=args.gpus,
    )


if __name__ == "__main__":
    main()


__all__ = ["FORMAT", "calibrate", "load_da3_gt_scale"]
