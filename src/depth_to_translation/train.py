"""Train/evaluate depth-to-translation with ``conda env``.

Example::

    PYTHONPATH=project/src conda run -n env python -m depth_to_translation.train \
      --max-steps 100000

GPU selection::

    PYTHONPATH=project/src python -m depth_to_translation.train --gpus 0,1,2

``torchrun`` may be used unchanged for multi-GPU training.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_for_futures
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP

# Support both the documented package invocation
# ``python -m depth_to_translation.train`` and the convenient direct
# invocation from this directory (``python train.py``).  In the latter case
# Python puts ``depth_to_translation`` itself on sys.path, not its parent
# ``project/src``, so relative imports have no package context.
if __package__ in {None, ""}:
    _SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))
    from depth_to_translation.config import DepthToTranslationConfig
    from depth_to_translation.data import DepthTranslationDataset, SceneSample
    from depth_to_translation.model import ObjectTranslationTransformer
else:
    from .config import DepthToTranslationConfig
    from .data import DepthTranslationDataset, SceneSample
    from .model import ObjectTranslationTransformer


_DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def _autocast(device: torch.device, precision: str):
    """Return the single mixed-precision context used by train and eval.

    Model parameters remain fp32 for optimizer stability; CUDA matmuls,
    attention and FFNs execute in the requested low-precision dtype.  BF16
    does not need loss scaling, while the helper is also correct for fp16.
    """
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be fp32, bf16, or fp16")
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def _distributed() -> tuple[int, int, bool]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    enabled = world > 1
    if enabled and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return rank, world, enabled


def _device(config: DepthToTranslationConfig, rank: int) -> torch.device:
    if config.device != "auto":
        device = torch.device(config.device)
    elif torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        device = torch.device("cuda", local_rank % max(1, torch.cuda.device_count()))
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def _parse_gpu_ids(value: str | None) -> list[str]:
    """Parse the user-facing ``--gpus 0,1,2`` spelling."""
    if value is None:
        return []
    ids = [item.strip() for item in str(value).split(",") if item.strip()]
    if not ids or any(not item.isdigit() for item in ids):
        raise ValueError("--gpus must be a comma-separated list such as 0,1,2")
    if len(set(ids)) != len(ids):
        raise ValueError("--gpus cannot contain duplicate device ids")
    return ids


def _strip_gpus_argument(argv: list[str]) -> list[str]:
    """Remove ``--gpus`` before forwarding arguments to torch.distributed.run."""
    result: list[str] = []
    skip_value = False
    for argument in argv:
        if skip_value:
            skip_value = False
            continue
        if argument == "--gpus":
            skip_value = True
            continue
        if argument.startswith("--gpus="):
            continue
        result.append(argument)
    if skip_value:
        raise ValueError("--gpus requires a value such as 0,1,2")
    return result


class _SamplePrefetcher:
    """Prepare one future sample on a dedicated stream of the data GPU."""

    def __init__(self, dataset: DepthTranslationDataset, rank: int):
        self.dataset = dataset
        self.rank = int(rank)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dtt-prefetch")
        self.stream = torch.cuda.Stream(device=dataset.device) if dataset.device.type == "cuda" else None

    def _build(self, step: int) -> SceneSample:
        if self.stream is None:
            return self.dataset.sample_training(int(step), sample_rank=self.rank)
        torch.cuda.set_device(self.dataset.device)
        try:
            with torch.cuda.stream(self.stream):
                sample = self.dataset.sample_training(
                    int(step),
                    sample_rank=self.rank,
                    _synchronize_cuda=True,
                )
        finally:
            # Fence failed draws as well before the main thread advances.
            self.stream.synchronize()
        return sample

    def submit(self, step: int) -> Future[SceneSample]:
        return self.executor.submit(self._build, int(step))

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)


def _maybe_relaunch_for_gpus(args: argparse.Namespace) -> None:
    """Apply ``--gpus`` and auto-launch DDP for plain ``python`` invocations."""
    gpu_ids = _parse_gpu_ids(args.gpus)
    if not gpu_ids:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    # A direct ``python train.py`` invocation does not inherit PYTHONPATH from
    # the shell.  The DDP child is started with ``-m`` and therefore needs the
    # source root explicitly in its environment.
    source_root = str(Path(__file__).resolve().parents[1])
    pythonpath = os.environ.get("PYTHONPATH", "")
    path_entries = [item for item in pythonpath.split(os.pathsep) if item]
    if source_root not in path_entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([source_root, *path_entries])
    if not torch.cuda.is_available():
        raise RuntimeError("--gpus was provided, but CUDA is not available in the selected conda environment")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if len(gpu_ids) <= 1 or world_size > 1:
        return

    # ``python -m depth_to_translation.train --gpus 0,1,2`` is intentionally
    # equivalent to a three-process torchrun command.  The child processes do
    # not receive --gpus, so this branch cannot recursively relaunch.
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(len(gpu_ids)),
        "-m",
        "depth_to_translation.train",
        *_strip_gpus_argument(sys.argv[1:]),
    ]
    completed = subprocess.run(command, env=os.environ.copy(), check=False)
    raise SystemExit(int(completed.returncode))


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)), encoding="utf-8")
    os.replace(temporary, path)


def _append_training_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSONL record containing exactly the tqdm diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _sample_exception(exc: Exception, *, step: int, rank: int, stage: str) -> dict[str, Any]:
    return {
        **getattr(exc, "sample_context", {}),
        "step": int(step), "rank": int(rank), "stage": stage,
        "reason": "sample_exception", "error_type": type(exc).__name__,
        "error": str(exc), "traceback": traceback.format_exc(),
    }


def _sample_training_step(
    dataset: DepthTranslationDataset, step: int, *, rank: int, world: int,
    device: torch.device, distributed: bool, sample_future: Future[SceneSample] | None = None,
) -> tuple[SceneSample | None, list[dict[str, Any]]]:
    """Agree on sample failures before any rank enters DDP forward/backward."""
    sample, failure = None, None
    try:
        sample = (sample_future.result() if sample_future is not None
                  else dataset.sample_training(step, sample_rank=rank))
    except Exception as exc:
        failure = _sample_exception(exc, step=step, rank=rank, stage="training")
    failed = torch.tensor(int(failure is not None), device=device, dtype=torch.int64)
    if distributed:
        dist.all_reduce(failed, op=dist.ReduceOp.SUM)
    if not int(failed.item()):
        return sample, []
    if distributed:
        failures = [None] * world
        dist.all_gather_object(failures, failure)
    else:
        failures = [failure]
    # Successful ranks discard their samples too: no dummy forward, Adam
    # moment/weight-decay update or pending DDP reduction for this iteration.
    return None, [record for record in failures if record is not None]


def _record_sample_exceptions(output_dir: Path, failures: list[dict[str, Any]]) -> None:
    for failure in failures:
        _append_training_log(output_dir / "sample_errors.jsonl", failure)
        print(
            f"[WARN] {failure['stage']} step={failure['step']} rank={failure['rank']} "
            f"scene={failure.get('scene_id')} skipped: "
            f"{failure['error_type']}: {failure['error']}",
            flush=True,
        )


def _sphere_points(center: np.ndarray, radius: float = 0.05, rings: int = 6, segments: int = 16) -> np.ndarray:
    """Sample a small deterministic sphere for center markers in a PLY."""
    center = np.asarray(center, dtype=np.float32).reshape(3)
    points = [center]
    for ring in range(1, rings + 1):
        polar = np.pi * ring / float(rings + 1)
        sin_polar, cos_polar = np.sin(polar), np.cos(polar)
        for segment in range(segments):
            azimuth = 2.0 * np.pi * segment / float(segments)
            points.append(center + float(radius) * np.asarray(
                [sin_polar * np.cos(azimuth), sin_polar * np.sin(azimuth), cos_polar],
                dtype=np.float32,
            ))
    points.extend((center + np.asarray([0.0, 0.0, sign * radius], dtype=np.float32) for sign in (-1.0, 1.0)))
    return np.stack(points, axis=0)


def _write_object_ply(
    path: Path,
    points: np.ndarray,
    *,
    cloud_color: tuple[int, int, int],
    center: np.ndarray | None = None,
    center_color: tuple[int, int, int] | None = None,
    comment: str,
) -> None:
    """Write one object cloud and an optional colored center sphere."""
    vertices: list[tuple[float, float, float, int, int, int]] = [
        (float(point[0]), float(point[1]), float(point[2]), *cloud_color)
        for point in np.asarray(points, dtype=np.float32)
    ]
    if center is not None and center_color is not None:
        vertices.extend(
            (float(point[0]), float(point[1]), float(point[2]), *center_color)
            for point in _sphere_points(center)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"comment {comment}\n")
        handle.write(f"element vertex {len(vertices)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for x, y, z, red, green, blue in vertices:
            handle.write(f"{x:.7g} {y:.7g} {z:.7g} {red} {green} {blue}\n")
    os.replace(temporary, path)


def _safe_eval_name(value: str, *, fallback: str) -> str:
    """Make an object identifier safe and stable as an evaluation folder."""

    normalized = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in str(value)
    ).strip("._")
    return normalized[:96] or fallback


def _evaluation_rgb_views(sample: SceneSample) -> np.ndarray | None:
    """Return selected RGB views as ``[V,H,W,3]`` uint8, if available."""

    value = sample.metadata.get("rgb")
    if value is None:
        return None
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        if tensor.ndim != 4:
            return None
        if tensor.shape[-1] != 3 and tensor.shape[1] == 3:
            tensor = tensor.permute(0, 2, 3, 1)
        value = tensor.numpy()
    array = np.asarray(value)
    if array.ndim != 4 or array.shape[-1] != 3:
        return None
    if np.issubdtype(array.dtype, np.floating) and float(array.max(initial=0.0)) <= 1.0:
        array = array * 255.0
    return np.ascontiguousarray(np.clip(array, 0.0, 255.0).astype(np.uint8))


def _write_object_scene_views(
    object_dir: Path,
    sample: SceneSample,
    obj,
) -> list[dict[str, object]]:
    """Save selected scene views and true instance-mask overlays per object."""

    rgb_views = _evaluation_rgb_views(sample)
    masks_value = sample.metadata.get("selected_masks")
    if rgb_views is None or masks_value is None:
        return []
    masks = np.asarray(masks_value)
    if masks.ndim != 3 or int(masks.shape[0]) != int(rgb_views.shape[0]):
        return []
    background_ids = {
        int(mask_id)
        for mask_id in (sample.metadata.get("background_mask_ids") or ())
    }
    try:
        from PIL import Image
    except ImportError:
        return []
    views_dir = object_dir / "scene_views"
    views_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    selected_indices = list(sample.view_indices)
    for ordinal, (rgb, instance_mask) in enumerate(zip(rgb_views, masks)):
        global_view_index = (
            int(selected_indices[ordinal])
            if ordinal < len(selected_indices)
            else ordinal
        )
        if bool(obj.is_background):
            object_mask = np.isin(instance_mask, tuple(background_ids)) if background_ids else np.zeros(instance_mask.shape, dtype=bool)
        else:
            object_mask = instance_mask == int(obj.mask_id)
        # Keep both the unmodified extracted view and the requested overlay;
        # the binary mask makes the result usable for downstream diagnostics.
        stem = f"view_{global_view_index:04d}"
        Image.fromarray(rgb).save(views_dir / f"{stem}_rgb.png")
        Image.fromarray((object_mask.astype(np.uint8) * 255)).save(
            views_dir / f"{stem}_mask.png"
        )
        overlay = rgb.astype(np.float32)
        resized_mask = object_mask
        if resized_mask.shape != rgb.shape[:2]:
            resized_mask = np.asarray(
                Image.fromarray(resized_mask.astype(np.uint8) * 255).resize(
                    (rgb.shape[1], rgb.shape[0]), resample=Image.Resampling.NEAREST
                )
            ) > 0
        overlay[resized_mask] = (
            0.55 * overlay[resized_mask]
            + 0.45 * np.asarray((255.0, 64.0, 32.0), dtype=np.float32)
        )
        Image.fromarray(np.clip(overlay, 0.0, 255.0).astype(np.uint8)).save(
            views_dir / f"{stem}_overlay.png"
        )
        records.append(
            {
                "view_ordinal": ordinal,
                "view_index": global_view_index,
                "rgb": f"scene_views/{stem}_rgb.png",
                "mask": f"scene_views/{stem}_mask.png",
                "overlay": f"scene_views/{stem}_overlay.png",
                "mask_pixels": int(np.count_nonzero(object_mask)),
            }
        )
    _save_json(object_dir / "scene_views.json", {"views": records})
    return records


def _write_eval(output_dir: Path, step: int, sample: SceneSample, prediction: torch.Tensor, dataset: DepthTranslationDataset) -> None:
    eval_dir = output_dir / "evaluations" / f"step_{step:08d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred = prediction.detach().cpu().float().numpy()
    if pred.ndim != 2 or pred.shape[-1] != 3:
        raise ValueError("prediction must have shape [N,3] (center xyz)")
    pred_center = pred
    target = sample.target_centers.detach().cpu().float().numpy()
    valid = sample.target_valid.cpu().numpy().astype(bool)
    rows = []
    decoded_visuals: list[np.ndarray | None] = []
    for index, obj in enumerate(sample.objects):
        object_dir = eval_dir / (
            f"object_{index:04d}_{_safe_eval_name(obj.object_id, fallback=f'mask_{obj.mask_id}') }"
        )
        object_dir.mkdir(parents=True, exist_ok=True)
        view_records = _write_object_scene_views(object_dir, sample, obj)
        rows.append({"index": index, "mask_id": int(obj.mask_id), "object_id": obj.object_id, "category": obj.category, "is_background": obj.is_background, "target_valid": bool(valid[index]), "predicted_local_center": pred_center[index].tolist(), "actual_local_center": target[index].tolist(), "pc_center_da3": obj.pc_center.tolist(), "pc_scale_da3": float(obj.pc_scale), "raw_point_count": int(obj.raw_point_count), "filtered_point_count": int(getattr(obj, "filtered_point_count", 0)), "point_count": int(obj.points_raw.shape[0]), "evaluation_directory": object_dir.name, "scene_view_count": len(view_records)})
        np.savez_compressed(
            eval_dir / f"object_{index:04d}_raw.npz",
            points=obj.points_normalized.numpy(),
            points_raw=obj.points_raw.numpy(),
            vecset_tokens=obj.tokens.numpy(),
            anchor_points_first=obj.anchor_points_first.numpy(),
            anchor_points_camera=obj.anchor_points_camera.numpy(),
            anchor_visual_mean=obj.anchor_visual_mean.numpy(),
            anchor_visual_variance=obj.anchor_visual_variance.numpy(),
            anchor_visible=obj.anchor_visible.numpy(),
            anchor_visual_views=obj.anchor_visual_views.numpy(),
        )
        cloud_color = (150, 150, 150) if obj.is_background else (
            int(70 + (index * 97) % 170),
            int(70 + (index * 53) % 170),
            int(70 + (index * 151) % 170),
        )
        _write_object_ply(
            eval_dir / f"object_{index:04d}_fps_gt.ply",
            obj.points_normalized.numpy(),
            cloud_color=cloud_color,
            center=target[index] if valid[index] else None,
            center_color=(40, 230, 70),
            comment="FPS local incomplete cloud; green=ground_truth_center",
        )
        # VecSetX is an encoder, so the faithful geometry visualization is its
        # 1024 normalized query anchors rather than a fabricated occupancy
        # decoder output.
        anchors_local = ((obj.anchor_points_first - obj.pc_center) / obj.pc_scale.clamp_min(1e-6)).numpy()
        np.savez_compressed(
            eval_dir / f"object_{index:04d}_vecsetx_anchors.npz",
            points=anchors_local,
        )
        _write_object_ply(
            eval_dir / f"object_{index:04d}_vecsetx_anchors.ply",
            anchors_local,
            cloud_color=cloud_color,
            center=pred_center[index] if not obj.is_background else None,
            center_color=(235, 45, 45),
            comment="VecSetX geometric anchors; red=predicted_center",
        )
        decoded_visuals.append(anchors_local)
    _save_json(
        eval_dir / "centers.json",
        {
            "scene_id": sample.scene_id,
            "subset": sample.subset,
            "view_indices": list(sample.view_indices),
            "background_mask_ids": list(sample.metadata.get("background_mask_ids") or ()),
            "filtered_background_mask_ids": list(
                sample.metadata.get("filtered_background_mask_ids") or ()
            ),
            "point_filtered_background_mask_ids": list(
                sample.metadata.get("point_filtered_background_mask_ids") or ()
            ),
            "objects": rows,
            "units_contract": "GT centers stay in clean first-camera coordinates; normalized by the observed partial frame",
            "geometry_rebase": sample.metadata.get("geometry_rebase"),
            "depth_calibration": sample.metadata.get("depth_calibration"),
        },
    )
    try:
        import matplotlib.pyplot as plt
        for index, obj in enumerate(sample.objects):
            figure = plt.figure(figsize=(12, 6))
            raw_axis = figure.add_subplot(121, projection="3d")
            decoded_axis = figure.add_subplot(122, projection="3d")
            points = obj.points_normalized.numpy()
            raw_axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, alpha=0.15 if obj.is_background else 0.35)
            if not obj.is_background:
                if valid[index]:
                    raw_axis.scatter(*target[index], marker="x", s=35, c="green")
            decoded = decoded_visuals[index]
            if decoded is not None:
                decoded_axis.scatter(decoded[:, 0], decoded[:, 1], decoded[:, 2], s=1, alpha=0.25)
                if not obj.is_background:
                    decoded_axis.scatter(*pred_center[index], marker="o", s=25, c="red")
            for axis in (raw_axis, decoded_axis):
                plotted = [points]
                if decoded is not None:
                    plotted.append(decoded)
                if valid[index]:
                    plotted.append(target[index][None])
                if not obj.is_background:
                    plotted.append(pred_center[index][None])
                all_points = np.concatenate(plotted, axis=0)
                lower = all_points.min(axis=0)
                upper = all_points.max(axis=0)
                center = (lower + upper) * 0.5
                radius = max(float((upper - lower).max()) * 0.6, 0.6)
                axis.set_xlim(center[0] - radius, center[0] + radius)
                axis.set_ylim(center[1] - radius, center[1] + radius)
                axis.set_zlim(center[2] - radius, center[2] + radius)
            raw_axis.set_title("FPS local cloud (green=GT)")
            decoded_axis.set_title("VecSetX anchors (red=prediction)")
            figure.suptitle(f"{sample.scene_id} / object {index:04d} ({obj.object_id})")
            figure.tight_layout()
            figure.savefig(eval_dir / f"object_{index:04d}_pointcloud.png", dpi=150)
            plt.close(figure)
    except Exception as exc:
        _save_json(eval_dir / "visualization_error.json", {"error": repr(exc)})


def _loss(prediction: torch.Tensor, sample: SceneSample) -> torch.Tensor:
    if prediction.ndim != 2 or prediction.shape[-1] != 3:
        raise ValueError("prediction must have shape [N,3] (center xyz)")
    center_valid = sample.target_valid.to(prediction.device)
    if not bool(center_valid.any()):
        return prediction.reshape(-1)[:0].sum()
    return torch.nn.functional.smooth_l1_loss(
        prediction[center_valid],
        sample.target_centers.to(prediction.device)[center_valid],
        beta=0.05,
    )


def _optimization_step(
    model, sample: SceneSample, optimizer, scaler, *, device: torch.device,
    precision: str, gradient_clip: float, distributed: bool,
) -> tuple[torch.Tensor, int]:
    """Average supervised ranks only; an entirely empty draw changes no state."""
    supervised = bool(sample.target_valid.any())
    active = torch.tensor(int(supervised), device=device, dtype=torch.int64)
    if distributed:
        dist.all_reduce(active, op=dist.ReduceOp.SUM)
    active_ranks = int(active.item())
    optimizer.zero_grad(set_to_none=True)
    if active_ranks == 0:
        # Even zero gradients would advance Adam moments and weight decay.
        # No DDP forward means no pending reducer work on the following step.
        return torch.zeros((), device=device), 0

    hooks = []
    if not supervised:
        # Participate in the same DDP backward with exactly zero local
        # gradients. Hooks run before the reducer; they also guard against
        # NaN Jacobians in an unlabelled sample (0 * NaN is not zero).
        hooks = [p.register_hook(torch.zeros_like) for p in model.parameters() if p.requires_grad]
    try:
        with _autocast(device, precision):
            prediction = model(*_model_inputs(sample, device, non_blocking=True))
            loss = _loss(prediction, sample)
        world = dist.get_world_size() if distributed else 1
        scaler.scale(loss * (world / active_ranks)).backward()
    finally:
        for hook in hooks:
            hook.remove()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), active_ranks


def _skipped_samples(sample: SceneSample, active_ranks: int, *, rank: int, world: int, distributed: bool) -> list[dict]:
    if active_ranks == world:
        return []
    skipped = None
    if not bool(sample.target_valid.any()):
        skipped = {
            "rank": rank, "scene_id": sample.scene_id, "subset": sample.subset,
            "source_view_index": sample.metadata.get("source_view_index"),
            "reason": sample.metadata.get("skip_reason") or "no_valid_foreground_targets",
            "target_skip_reasons": sample.metadata.get("target_skip_reasons", {}),
            "rho_s": sample.metadata.get("rho_s"),
            "rho_valid_pixels": sample.metadata.get("rho_valid_pixels"),
            "point_filtered_background_mask_ids": sample.metadata.get("point_filtered_background_mask_ids", []),
        }
    if distributed:
        records = [None] * world
        dist.all_gather_object(records, skipped)
    else:
        records = [skipped]
    return [record for record in records if record is not None]


def _model_inputs(
    sample: SceneSample,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Move one sample to CUDA without duplicating per-view summaries.

    When per-view DINO features are present, ``ObjectTranslationTransformer``
    recomputes mean/variance from those views.  Passing the precomputed pair as
    well only retains an unnecessary second [N,1024,1024] input in the
    checkpoint graph.  Summary-only samples still pass both tensors.
    """
    tokens = sample.tokens.to(device, non_blocking=non_blocking)
    observation_metadata = sample.observation_metadata.to(device, non_blocking=non_blocking)
    anchor_geometry = sample.anchor_geometry.to(device, non_blocking=non_blocking)
    anchor_visual_views = sample.anchor_visual_views.to(device, non_blocking=non_blocking)
    anchor_visible = sample.anchor_visible.transpose(1, 2).to(device, non_blocking=non_blocking)
    has_per_view = anchor_visual_views.ndim == 4 and anchor_visual_views.shape[2] > 0
    if has_per_view:
        anchor_visual_mean = None
        anchor_visual_variance = None
    else:
        anchor_visual_mean = sample.anchor_visual_mean.to(device, non_blocking=non_blocking)
        anchor_visual_variance = sample.anchor_visual_variance.to(device, non_blocking=non_blocking)
    return (
        tokens,
        observation_metadata,
        anchor_geometry,
        anchor_visual_mean,
        anchor_visual_variance,
        anchor_visual_views,
        anchor_visible,
    )


def _global_loss_diagnostics(
    loss: torch.Tensor,
    sample: SceneSample,
    device: torch.device,
    world: int,
    distributed: bool,
) -> tuple[float, float, float, float, float, float, int, int, int]:
    """Return globally reduced loss and target/scale diagnostics.

    The target statistics are deliberately shown with the loss.  A very small
    partial-cloud scale can make the local target centre arbitrarily large,
    which is the most useful first diagnostic for an unexpectedly large loss.
    """
    valid = sample.target_valid.bool()
    target = sample.target_centers.float()
    valid_count_local = int(valid.sum())
    scale_valid_count_local = int(sample.target_scale_valid.sum())
    ignored_count_local = int(((~sample.object_is_background) & (~valid)).sum())
    if bool(valid.any()):
        valid_target = target[valid]
        target_abs_max = float(valid_target.abs().max())
        target_abs_mean = float(valid_target.abs().mean())
    else:
        target_abs_max = 0.0
        target_abs_mean = 0.0
    scales = sample.pc_log_scales.float().exp()[valid]
    scale_min = float(scales.min()) if scales.numel() else float("inf")
    scale_valid = sample.target_scale_valid.bool()
    target_log_scales = sample.target_log_scales.float().reshape(-1)[scale_valid]
    if target_log_scales.numel():
        log_scale_abs_max = float(target_log_scales.abs().max())
        log_scale_abs_mean = float(target_log_scales.abs().mean())
    else:
        log_scale_abs_max = 0.0
        log_scale_abs_mean = 0.0

    loss_value = torch.tensor(float(loss.detach()), device=device, dtype=torch.float32)
    max_value = torch.tensor(target_abs_max, device=device, dtype=torch.float32)
    mean_sum_value = torch.tensor(target_abs_mean * valid_count_local * 3.0, device=device, dtype=torch.float32)
    coordinate_count_value = torch.tensor(float(valid_count_local * 3), device=device, dtype=torch.float32)
    object_count_value = torch.tensor(float(valid_count_local), device=device, dtype=torch.float32)
    scale_count_value = torch.tensor(float(scale_valid_count_local), device=device, dtype=torch.float32)
    ignored_value = torch.tensor(float(ignored_count_local), device=device, dtype=torch.float32)
    scale_value = torch.tensor(scale_min, device=device, dtype=torch.float32)
    log_scale_max_value = torch.tensor(log_scale_abs_max, device=device, dtype=torch.float32)
    log_scale_sum_value = torch.tensor(log_scale_abs_mean * scale_valid_count_local, device=device, dtype=torch.float32)
    if distributed:
        loss_sum = loss_value * float(valid_count_local)
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(coordinate_count_value, op=dist.ReduceOp.SUM)
        dist.all_reduce(object_count_value, op=dist.ReduceOp.SUM)
        dist.all_reduce(scale_count_value, op=dist.ReduceOp.SUM)
        dist.all_reduce(ignored_value, op=dist.ReduceOp.SUM)
        loss_value = loss_sum / object_count_value.clamp_min(1.0)
        dist.all_reduce(max_value, op=dist.ReduceOp.MAX)
        dist.all_reduce(mean_sum_value, op=dist.ReduceOp.SUM)
        mean_value = mean_sum_value / coordinate_count_value.clamp_min(1.0)
        dist.all_reduce(scale_value, op=dist.ReduceOp.MIN)
        dist.all_reduce(log_scale_max_value, op=dist.ReduceOp.MAX)
        dist.all_reduce(log_scale_sum_value, op=dist.ReduceOp.SUM)
        log_scale_mean_value = log_scale_sum_value / scale_count_value.clamp_min(1.0)
    else:
        mean_value = mean_sum_value / coordinate_count_value.clamp_min(1.0)
        log_scale_mean_value = log_scale_sum_value / scale_count_value.clamp_min(1.0)
    if not np.isfinite(float(scale_value)):
        scale_value = torch.zeros_like(scale_value)
    valid_count = int(round(float(object_count_value)))
    scale_valid_count = int(round(float(scale_count_value)))
    return (float(loss_value), float(max_value), float(mean_value), float(scale_value), float(log_scale_max_value), float(log_scale_mean_value), valid_count, scale_valid_count, int(round(float(ignored_value))))


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Depth-to-translation trainer")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_DEFAULT_CONFIG_PATH),
        help=f"YAML configuration (default: {_DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--index-path", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--geometry-workers", type=int, default=None)
    parser.add_argument("--codvae-batch-size", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--precision", type=str, choices=("fp32", "bf16", "fp16"), default=None)
    parser.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true", default=None)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--sample-prefetch", dest="sample_prefetch", action="store_true", default=None)
    parser.add_argument("--no-sample-prefetch", dest="sample_prefetch", action="store_false")
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="GPU ids, comma separated (for example: 0,1,2); plain python auto-launches DDP",
    )
    return parser.parse_args()


def _config_from_args(args: argparse.Namespace) -> DepthToTranslationConfig:
    value: dict[str, Any] = {}
    # Also apply the source-file default when this helper is called directly
    # with a Namespace whose config field is None (as in programmatic use).
    config_path = Path(args.config) if args.config else _DEFAULT_CONFIG_PATH
    import yaml
    if args.config and not config_path.exists():
        raise FileNotFoundError(f"Depth-to-translation config not found: {config_path}")
    value = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config = DepthToTranslationConfig.from_dict(value)
    for key, arg in (("dataset_root", args.dataset_root), ("output_dir", args.output_dir), ("index_path", args.index_path), ("max_steps", args.max_steps), ("eval_every", args.eval_every), ("checkpoint_every", getattr(args, "checkpoint_every", None)), ("geometry_workers", args.geometry_workers), ("codvae_batch_size", args.codvae_batch_size), ("resume", args.resume), ("device", args.device), ("precision", getattr(args, "precision", None)), ("gradient_checkpointing", getattr(args, "gradient_checkpointing", None)), ("sample_prefetch", getattr(args, "sample_prefetch", None))):
        if arg is not None:
            setattr(config, key, arg)
    config.__post_init__()
    return config


def main() -> None:
    args = _parse()
    _maybe_relaunch_for_gpus(args)
    config = _config_from_args(args)
    rank, world, distributed = _distributed()
    device = _device(config, rank)
    random.seed(config.seed + rank); np.random.seed(config.seed + rank); torch.manual_seed(config.seed + rank)
    output_dir = Path(config.output_dir).expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        _save_json(output_dir / "config.json", config.to_dict())
        training_log_path = output_dir / "training_log.jsonl"
        training_log_path.touch(exist_ok=True)

    # Build the persistent index once.  Other ranks wait and reuse the exact
    # committed JSON instead of hammering the staging filesystem in parallel.
    if distributed and rank != 0:
        dist.barrier()
    dataset = DepthTranslationDataset(config, device=device)
    if distributed and rank == 0:
        dist.barrier()
    if rank == 0:
        print(f"depth_to_translation index: {len(dataset)} complete scenes", flush=True)
        print("target contract: bbox -> dataset Z-up -> scene units -> clean GT first camera -> calibrated partial local frame (rho=1)", flush=True)
    model = ObjectTranslationTransformer.from_config(config).to(device)
    if not config.store_anchor_view_features:
        # The summary-only visual path has no view dimension, so its softmax
        # weighting is mathematically a singleton/no-op and deliberately
        # skips ``visual_weight_mlp``.  Mark those parameters frozen before
        # constructing the optimizer/DDP reducer; otherwise DDP with
        # ``find_unused_parameters=False`` reports them as an unfinished
        # reduction on the next iteration.
        model.visual_weight_mlp.requires_grad_(False)
    if rank == 0:
        print(
            f"depth_to_translation model: dim={model.model_dim}, "
            f"heads={config.model_heads}, layers={len(model.layers)}, "
            f"tokens={model.object_tokens} (position task, VecSetX anchors={config.geometry_tokens}, registers={config.register_tokens})",
            flush=True,
        )
        print(
            f"depth_to_translation runtime: precision={config.precision}, "
            f"cuda_autocast={device.type == 'cuda' and config.precision != 'fp32'}, "
            f"gradient_checkpointing={model.gradient_checkpointing}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    # BF16 has a wide exponent range and intentionally uses no GradScaler.
    # Keep a scaler only for the optional fp16 mode so that the default bf16
    # path is not merely a config label.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and config.precision == "fp16"
    )
    start_step = 0
    if config.resume:
        payload = torch.load(config.resume, map_location="cpu")
        try:
            model.load_state_dict(payload["model"], strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "The checkpoint has parameters incompatible with the current model."
            ) from exc
        optimizer.load_state_dict(payload["optimizer"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = config.learning_rate
        start_step = int(payload.get("step", -1)) + 1
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=False)
    model_for_io = model.module if isinstance(model, DDP) else model

    prefetcher = _SamplePrefetcher(dataset, rank) if config.sample_prefetch else None
    sample_future: Future[SceneSample] | None = None
    if prefetcher is not None:
        sample_future = prefetcher.submit(start_step)

    model.train()
    progress = tqdm(
        range(start_step, config.max_steps),
        total=config.max_steps,
        initial=start_step,
        desc="depth-to-translation",
        unit="step",
        dynamic_ncols=True,
        mininterval=0.0,
        miniters=1,
        disable=rank != 0,
    )
    try:
        for step in progress:
            sample, sample_failures = _sample_training_step(
                dataset, step, rank=rank, world=world, device=device,
                distributed=distributed, sample_future=sample_future,
            )
            if prefetcher is not None:
                sample_future = (prefetcher.submit(step + 1)
                                 if step + 1 < config.max_steps else None)
            if sample_failures:
                if rank == 0:
                    _record_sample_exceptions(output_dir, sample_failures)
                    _append_training_log(training_log_path, {
                        "step": int(step), "loss": None, "fg": 0, "scale_fg": 0,
                        "active_ranks": 0, "optimizer_step": False,
                        "skip_reason": "sample_exception", "skipped_samples": sample_failures,
                        "front3d_probability": config.front3d_probability,
                    })
                    progress.set_postfix(status="sample_exception", active_ranks=0, refresh=True)
            else:
                loss, active_ranks = _optimization_step(
                    model, sample, optimizer, scaler, device=device, precision=config.precision,
                    gradient_clip=config.gradient_clip, distributed=distributed,
                )
                skipped_samples = _skipped_samples(
                    sample, active_ranks, rank=rank, world=world, distributed=distributed,
                )
                if (step + 1) % 1 == 0:
                    global_loss, target_abs_max, target_abs_mean, scale_min, log_scale_abs_max, log_scale_abs_mean, valid_fg, valid_scale_fg, ignored_fg = _global_loss_diagnostics(
                        loss, sample, device, world, distributed
                    )
                    if rank == 0:
                        diagnostics = {
                            "step": int(step),
                            "loss": float(global_loss),
                            "fg": int(valid_fg),
                            "scale_fg": int(valid_scale_fg),
                            "view_count": int(len(sample.view_indices)),
                            "scene_id": sample.scene_id,
                            "subset": sample.subset,
                            "data_source": sample.metadata.get("data_source", "formal"),
                            "source_view_index": sample.metadata.get("source_view_index"),
                            "source_rgb": sample.metadata.get("source_rgb"),
                            "front3d_probability": config.front3d_probability,
                            "active_ranks": active_ranks,
                            "optimizer_step": active_ranks > 0,
                            "skipped_samples": skipped_samples,
                            "ignored_fg": int(ignored_fg),
                            "target_max": float(target_abs_max),
                            "target_mean": float(target_abs_mean),
                            "scale_min": float(scale_min),
                            "log_scale_target_max": float(log_scale_abs_max),
                            "log_scale_target_mean": float(log_scale_abs_mean),
                        }
                        _append_training_log(training_log_path, diagnostics)
                        progress.set_postfix(
                            loss=f"{global_loss:.4g}",
                            fg=int(valid_fg),
                            scale_fg=int(valid_scale_fg),
                            view_count=int(len(sample.view_indices)),
                            target_max=f"{target_abs_max:.3g}",
                            target_mean=f"{target_abs_mean:.3g}",
                            scale_min=f"{scale_min:.3g}",
                            log_scale_max=f"{log_scale_abs_max:.3g}",
                            refresh=True,
                        )
            run_eval = not sample_failures and (step + 1) % config.eval_every == 0
            run_checkpoint = (step + 1) % config.checkpoint_every == 0
            if run_eval or run_checkpoint:
                if distributed:
                    dist.barrier()
                if rank == 0:
                    if run_eval:
                        if sample_future is not None:
                            # Fence the producer without surfacing next-step
                            # failures here; that step will log and skip them.
                            wait_for_futures([sample_future])
                        model_for_io.eval()
                        try:
                            eval_dataset = dataset.for_evaluation() if "art" in config.subsets else dataset
                            eval_sample = eval_dataset.sample(
                                step + 1, randomize_view_count=True, sample_rank=0, build_targets=True
                            )
                            with torch.inference_mode():
                                with _autocast(device, config.precision):
                                    prediction_eval = model_for_io(
                                        *_model_inputs(eval_sample, device)
                                    )
                            _write_eval(output_dir, step + 1, eval_sample, prediction_eval, eval_dataset)
                        except Exception as exc:
                            _record_sample_exceptions(output_dir, [
                                _sample_exception(exc, step=step + 1, rank=0, stage="evaluation")
                            ])
                        finally:
                            model_for_io.train()
                    if run_checkpoint:
                        torch.save({"step": step, "model": model_for_io.state_dict(), "optimizer": optimizer.state_dict(), "config": config.to_dict()}, output_dir / f"checkpoint_{step + 1:08d}.pt")
                if distributed:
                    dist.barrier()
        progress.close()
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
