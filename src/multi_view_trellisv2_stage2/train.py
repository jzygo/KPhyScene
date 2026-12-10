"""Fine-tune TRELLIS.2 stage2 shape flow with partial multi-view geometry.

Shape-SLat targets are encoded on demand in the same process::

    python -m multi_view_trellisv2_stage2.train --gpus 0,1,2
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm


def _bootstrap_import() -> None:
    global __package__
    if __package__:
        return
    source_root = Path(__file__).resolve().parents[1]
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    __package__ = "multi_view_trellisv2_stage2"


_bootstrap_import()

from .batching import build_raw_stage2_batch  # noqa: E402
from .config import ExperimentConfig, load_config, resolve_paths  # noqa: E402
from .dataset import Stage2Dataset  # noqa: E402
from .evaluation import Stage2Evaluator  # noqa: E402
from .model import PartialGeometryStage2  # noqa: E402
from .shape_cache import (  # noqa: E402
    cache_from_config,
    get_or_encode_shape_target,
)
from .trellis import configure_sparse_backends, load_shape_encoder  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml"))
    )
    parser.add_argument("--gpus", default=None, help="physical GPU IDs, e.g. 0,1,2")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--_ddp-child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _gpu_ids(value: str | None) -> list[str]:
    return [] if value is None else [item.strip() for item in value.split(",") if item.strip()]


def _maybe_relaunch(argv: list[str] | None, args: argparse.Namespace) -> None:
    ids = _gpu_ids(args.gpus)
    if len(ids) <= 1 or "RANK" in os.environ or args._ddp_child:
        if len(ids) == 1 and "RANK" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    child = list(sys.argv[1:] if argv is None else argv)
    child = [item for item in child if item != "--_ddp-child"] + ["--_ddp-child"]
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node", str(len(ids)), "-m",
        "multi_view_trellisv2_stage2.train", *child,
    ]
    raise SystemExit(subprocess.run(command, env=env, check=False).returncode)


def _override(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    if args.max_steps is not None:
        config.train.max_steps = int(args.max_steps)
    if args.eval_every is not None:
        config.train.eval_every = int(args.eval_every)
    if args.save_every is not None:
        config.train.save_every = int(args.save_every)
    if args.device is not None:
        config.train.device = str(args.device)
    if args.resume is not None:
        config.train.resume = str(args.resume)
    return config


def _distributed_state(requested: str) -> tuple[int, int, int, torch.device, bool]:
    use_cuda = torch.cuda.is_available() and str(requested).lower() not in {"cpu", "mps"}
    if "RANK" not in os.environ:
        return 0, 0, 1, torch.device("cuda", 0) if use_cuda else torch.device("cpu"), False
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    torch.distributed.init_process_group(
        backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world
    )
    return rank, local_rank, world, device, True


def _seed_all(seed: int, rank: int) -> None:
    value = int(seed) + int(rank) * 100003
    random.seed(value)
    np.random.seed(value % (2**32 - 1))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


@contextmanager
def _rank_zero_maintenance(group: Any, *, timeout_seconds: float = 7200.0):
    """Keep peers off NCCL while rank zero saves or evaluates a whole scene."""
    if group is not None:
        torch.distributed.monitored_barrier(
            group=group, timeout=timedelta(seconds=timeout_seconds), wait_all_ranks=True
        )
    yield
    if group is not None:
        torch.distributed.monitored_barrier(
            group=group, timeout=timedelta(seconds=timeout_seconds), wait_all_ranks=True
        )


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda":
        return nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
        str(precision).lower()
    )
    return nullcontext() if dtype is None else torch.autocast("cuda", dtype=dtype)


def _core(model: torch.nn.Module) -> PartialGeometryStage2:
    return model.module if isinstance(model, DistributedDataParallel) else model


def _learning_rate_scale(update: int, *, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup followed by cosine decay to zero."""

    warmup = min(max(0, int(warmup_steps)), int(max_steps))
    update = max(0, int(update))
    if warmup and update < warmup:
        return min(1.0, float(update + 1) / float(warmup))
    progress = min(
        max(float(update - warmup) / float(max(int(max_steps) - warmup, 1)), 0.0),
        1.0,
    )
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    config: ExperimentConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "model": _core(model).trainable_state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": config.to_dict(),
    }
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_resume(
    path: str | None,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> int:
    """Restore training state; runtime settings always come from the current YAML."""
    if not path:
        return 0
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    loaded = _core(model).load_trainable_state_dict(state)
    if not loaded:
        raise ValueError(f"resume checkpoint has no compatible model parameters: {path}")
    try:
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
    except (KeyError, TypeError, ValueError):
        # Shape-compatible model restoration remains useful after an adapter
        # change; optimizer slots can safely restart in that case.
        pass
    return int(checkpoint.get("step", 0))


def _object_was_truncated(obj: Any) -> bool:
    """Return whether object-space clipping removed points from ``obj``.

    Stage2 keeps both the transformed mesh sample (``full_da3``) and the result
    after filtering points outside the bridged object cube (``full_local``).
    Comparing their point counts measures truncation without changing target
    construction.
    """

    full_da3 = torch.as_tensor(getattr(obj, "full_da3"))
    full_local = torch.as_tensor(getattr(obj, "full_local"))
    if full_da3.ndim != 2 or full_local.ndim != 2:
        raise ValueError(
            "prepared object geometry must have rank-2 full_da3/full_local tensors"
        )
    return int(full_local.shape[0]) < int(full_da3.shape[0])


def _required_redundancy_scale(
    obj: Any,
    *,
    partial_bound: float,
    clip_bound: float,
) -> float:
    """Report actual stage1 redundancy needed by the full cloud before bridging.

    This can be below the configured ``clip_bound / partial_bound``; the
    configured ratio is logged separately as ``current_redundancy_scale``.
    """

    partial_bound = float(partial_bound)
    clip_bound = float(clip_bound)
    if not np.isfinite(partial_bound) or partial_bound <= 0.0:
        raise ValueError("partial_bound must be finite and positive")
    if not np.isfinite(clip_bound) or clip_bound <= 0.0:
        raise ValueError("clip_bound must be finite and positive")
    if getattr(obj, "coarse_frame", None) is not None:
        source = (
            torch.as_tensor(obj.full_da3, dtype=torch.float64)
            - torch.as_tensor(obj.stage1_center_da3, dtype=torch.float64)
        ) / float(obj.stage1_partial_scale)
        finite = torch.isfinite(source).all(dim=-1)
        if not bool(finite.any()):
            return float("inf")
        return float(source[finite].abs().max()) / partial_bound
    # Compatibility for pre-bridge diagnostic objects.
    if getattr(obj, "object_space_scale", None) is not None:
        return 1.0
    full_da3 = torch.as_tensor(getattr(obj, "full_da3"))
    center = torch.as_tensor(getattr(obj, "predicted_center_da3"), dtype=full_da3.dtype)
    scale = torch.as_tensor(getattr(obj, "partial_scale"), dtype=full_da3.dtype)
    local = (full_da3 - center) / scale.clamp_min(1.0e-8)
    finite = torch.isfinite(local).all(dim=-1)
    if not bool(finite.any()):
        # No finite scale can bring NaN/Inf coordinates inside the cube.
        return float("inf")
    max_local_extent = float(local[finite].abs().max().item())
    return max_local_extent / partial_bound


def _gather_metrics(
    *,
    loss: torch.Tensor,
    grad_norm: torch.Tensor | float,
    views: int,
    tokens: int,
    object_count: int,
    truncated_object_count: int,
    required_redundancy_scale: float,
    target_cache_hit: bool,
    target_seconds: float,
    device: torch.device,
    distributed: bool,
    geometry_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    local = {
        "loss": float(loss.detach().float().item()),
        "grad_norm": float(torch.as_tensor(grad_norm).detach().float().item()),
        "views": int(views),
        "tokens": int(tokens),
        "object_count": int(object_count),
        "truncated_object_count": int(truncated_object_count),
        "required_redundancy_scale": float(required_redundancy_scale),
        "target_cache_hit": bool(target_cache_hit),
        "target_seconds": float(target_seconds),
    }
    if geometry_metrics is not None:
        local.update({"gap_loss": float(geometry_metrics["gap"].detach()),
                      "surface_loss": float(geometry_metrics["surface"].detach())})
    else:
        local.update(gap_loss=0.0, surface_loss=0.0)
    if not distributed:
        return [local]
    gathered: list[dict[str, Any] | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, local)
    return [value for value in gathered if value is not None]


def completed_geometry_step(step: int, config: ExperimentConfig) -> bool:
    return int(step) % max(1, int(config.model.geometry_loss_every)) == 0


def train(args: argparse.Namespace) -> None:
    config = resolve_paths(_override(load_config(args.config), args))
    if args.dry_run:
        print(json.dumps({
            "config": config.to_dict(),
            "target_preparation": (
                "online: load an existing per-sample shape target when present; "
                "otherwise run O-Voxel + shape encoder and persist it atomically"
            ),
        }, ensure_ascii=False, indent=2))
        return
    rank, local_rank, world, device, distributed = _distributed_state(config.train.device)
    if device.type != "cuda":
        raise RuntimeError("TRELLIS.2 sparse shape-flow fine-tuning requires CUDA")
    # Whole-scene evaluation can exceed NCCL's ten-minute watchdog.  Use a
    # separate host group for rank-zero work, leaving the training timeout intact.
    maintenance_group = (
        torch.distributed.new_group(
            backend="gloo",
            timeout=timedelta(seconds=float(config.train.maintenance_timeout_seconds)),
        )
        if distributed
        else None
    )
    _seed_all(config.train.seed, rank)
    configure_sparse_backends(config)
    output = Path(config.paths.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config_resolved.json").write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    # DDP broadcasts every registered flow/adapter parameter from rank zero;
    # peer ranks only construct the architecture from JSON.
    core_model = PartialGeometryStage2.from_config(
        config, device=device, load_weights=(not distributed or rank == 0)
    )
    if distributed:
        model: torch.nn.Module = DistributedDataParallel(
            core_model, device_ids=[local_rank], broadcast_buffers=False
        )
    else:
        model = core_model
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config.train.learning_rate),
        weight_decay=float(config.train.weight_decay),
        betas=(float(config.train.adam_beta1), float(config.train.adam_beta2)),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda update: _learning_rate_scale(
            update,
            warmup_steps=int(config.train.warmup_steps),
            max_steps=int(config.train.max_steps),
        ),
    )
    start_step = _load_resume(config.train.resume, model, optimizer, scheduler)
    configured_lr = float(config.train.learning_rate)
    current_lr = configured_lr * _learning_rate_scale(
        start_step,
        warmup_steps=int(config.train.warmup_steps),
        max_steps=int(config.train.max_steps),
    )
    for group in optimizer.param_groups:
        group["lr"] = current_lr
        group["initial_lr"] = configured_lr
    scheduler.base_lrs = [configured_lr] * len(scheduler.base_lrs)
    scheduler.last_epoch = start_step
    scheduler._last_lr = [current_lr] * len(scheduler.base_lrs)
    dataset = Stage2Dataset(config, device=device, rank=rank)
    cache = cache_from_config(config)
    # This frozen encoder is intentionally outside DDP/optimizer state.  Every
    # rank constructs the target for its own deterministic (step, rank) draw
    # immediately before the flow update.
    target_encoder = load_shape_encoder(config, device=device)
    evaluator = (
        Stage2Evaluator(
            _core(model), cache, target_encoder=target_encoder, device=device
        )
        if rank == 0
        else None
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=str(config.train.precision).lower() == "fp16"
    )
    from .geometry_loss import enabled as geometry_enabled, configure_geometry_decoder, geometry_losses, build_geometry_target
    geometry_decoder = None
    if geometry_enabled(config):
        from .trellis import load_visualization_components
        geometry_decoder = configure_geometry_decoder(load_visualization_components(config, device=device).shape_decoder)
    maximum = int(config.train.max_steps)
    log_path = output / "training_log.jsonl"
    log_handle = log_path.open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    progress = tqdm(
        total=maximum, initial=start_step, desc="TRELLIS.2 stage2",
        dynamic_ncols=True, disable=rank != 0,
    )
    model.train()
    run_started = time.perf_counter()
    try:
        for step in range(start_step, maximum):
            step_started = time.perf_counter()
            sample = dataset.sample(step, mix_front3d=True)
            obj = sample.objects[step % len(sample.objects)]
            apply_geometry_loss = (geometry_decoder is not None
                                   and geometry_enabled(config, sample)
                                   and completed_geometry_step(step, config))
            target_started = time.perf_counter()
            target_record, target_cache_hit = get_or_encode_shape_target(
                cache,
                target_encoder,
                sample,
                obj,
                config,
                device=device,
            )
            target_seconds = time.perf_counter() - target_started
            target_geometry = None
            if apply_geometry_loss:
                target_geometry = target_record.geometry_target
                if target_geometry is None:
                    target_geometry = build_geometry_target(sample, obj, config)
                # Keep the usual FM timestep schedule for ART objects without an auxiliary target.
                if config.model.surface_loss_weight == 0 and not target_geometry.gap_cells:
                    target_geometry = None
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.train.precision):
                raw = build_raw_stage2_batch(_core(model), obj, target_record, device=device)
                if target_geometry is not None:
                    raw.timestep = torch.rand((), device=device) * float(config.model.geometry_max_t)
                prediction = model(raw)
                if raw.prepared is None:
                    raise RuntimeError("stage2 DDP forward did not retain its FM target")
                loss = F.mse_loss(
                    prediction.float(), raw.prepared.target_velocity.feats.float()
                )
            geometry = None
            if target_geometry is not None:
                geometry = geometry_losses(_core(model), geometry_decoder, raw.prepared, prediction, target_geometry.to(device))
                loss = loss + geometry["total"]
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, float(config.train.gradient_clip)
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, float(config.train.gradient_clip)
                )
                optimizer.step()
            scheduler.step()
            completed = step + 1
            partial_bound = float(config.data.local_partial_bound)
            clip_bound = float(config.data.local_clip_bound)
            metrics = _gather_metrics(
                loss=loss,
                grad_norm=grad_norm,
                views=len(sample.view_indices),
                tokens=target_record.tokens,
                object_count=len(sample.objects),
                truncated_object_count=sum(
                    _object_was_truncated(item) for item in sample.objects
                ),
                required_redundancy_scale=max(
                    (
                        _required_redundancy_scale(
                            item,
                            partial_bound=partial_bound,
                            clip_bound=clip_bound,
                        )
                        for item in sample.objects
                    ),
                    default=1.0,
                ),
                target_cache_hit=target_cache_hit,
                target_seconds=target_seconds,
                geometry_metrics=geometry,
                device=device,
                distributed=distributed,
            )
            if rank == 0:
                object_counts = [int(item["object_count"]) for item in metrics]
                truncated_object_counts = [
                    int(item["truncated_object_count"]) for item in metrics
                ]
                required_redundancy_scales = [
                    float(item["required_redundancy_scale"]) for item in metrics
                ]
                total_objects = sum(object_counts)
                total_truncated_objects = sum(truncated_object_counts)
                record = {
                    "step": completed,
                    "loss": float(np.mean([item["loss"] for item in metrics])),
                    "loss_per_rank": [item["loss"] for item in metrics],
                    "gap_loss": float(np.mean([item["gap_loss"] for item in metrics])),
                    "surface_loss": float(np.mean([item["surface_loss"] for item in metrics])),
                    "gradient_norm_per_rank": [item["grad_norm"] for item in metrics],
                    "view_count_per_rank": [item["views"] for item in metrics],
                    "shape_tokens_per_rank": [item["tokens"] for item in metrics],
                    "object_count": total_objects,
                    "truncated_object_count": total_truncated_objects,
                    "object_count_per_rank": object_counts,
                    "truncated_object_count_per_rank": truncated_object_counts,
                    "required_redundancy_scale_per_rank": required_redundancy_scales,
                    # Redundancy in the source stage1 cube before AABB bridging.
                    "current_redundancy_scale": clip_bound / partial_bound,
                    "required_redundancy_scale": max(required_redundancy_scales),
                    "truncated_object_ratio_per_rank": [
                        (
                            float(truncated_count) / float(object_count)
                            if object_count
                            else 0.0
                        )
                        for truncated_count, object_count in zip(
                            truncated_object_counts, object_counts
                        )
                    ],
                    "truncated_object_ratio": (
                        float(total_truncated_objects) / float(total_objects)
                        if total_objects
                        else 0.0
                    ),
                    "target_cache_hit_per_rank": [
                        item["target_cache_hit"] for item in metrics
                    ],
                    "target_seconds_per_rank": [
                        item["target_seconds"] for item in metrics
                    ],
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "scene_id": str(sample.scene_id),
                    "subset": str(sample.subset),
                    "data_source": sample.metadata.get("data_source", "formal"),
                    "source_view_index": sample.metadata.get("source_view_index", -1),
                    "selected_view_indices": [int(view) for view in sample.view_indices],
                    "front3d_probability": float(config.data.front3d_probability),
                    "object_id": str(obj.object_id),
                    "mask_id": int(obj.mask_id),
                    "shape_cache_key": target_record.key,
                    "step_seconds": time.perf_counter() - step_started,
                    "elapsed_seconds": time.perf_counter() - run_started,
                }
                if log_handle is None:
                    raise RuntimeError("rank-zero training log is not open")
                log_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                progress.update(1)
                progress.set_postfix(
                    loss=f"{record['loss']:.6f}",
                    tokens=target_record.tokens,
                    truncated=f"{record['truncated_object_ratio']:.1%}",
                    target="cached" if target_cache_hit else "built",
                )
            save_due = completed % max(1, int(config.train.save_every)) == 0
            eval_due = completed % max(1, int(config.train.eval_every)) == 0
            if save_due or eval_due:
                with _rank_zero_maintenance(
                    maintenance_group,
                    timeout_seconds=config.train.maintenance_timeout_seconds,
                ):
                    if rank == 0 and save_due:
                        _save_checkpoint(
                            output / f"checkpoint_{completed:08d}.pt",
                            model, optimizer, scheduler, completed, config,
                        )
                    if rank == 0 and eval_due and evaluator is not None:
                        eval_started = time.perf_counter()
                        print(f"[stage2 eval] step={completed} sampling scene", flush=True)
                        try:
                            eval_sample = dataset.sample(
                                completed,
                                randomize_view_count=True,
                                evaluation=True,
                                # Inspect every usable object, unlike training.
                                single_object=False,
                            )
                            evaluator.evaluate_scene(
                                eval_sample,
                                output / "visualizations" / f"step_{completed:08d}",
                                step=completed,
                            )
                        except Exception as exc:
                            error = output / "visualizations" / f"step_{completed:08d}.error.txt"
                            error.parent.mkdir(parents=True, exist_ok=True)
                            error.write_text(repr(exc), encoding="utf-8")
                            print(f"[stage2 eval] step={completed} failed: {exc!r}", flush=True)
                        finally:
                            print(
                                f"[stage2 eval] step={completed} finished in "
                                f"{time.perf_counter() - eval_started:.1f}s",
                                flush=True,
                            )
                model.train()
    finally:
        progress.close()
        if log_handle is not None:
            log_handle.close()
        dataset.close()
    with _rank_zero_maintenance(
        maintenance_group, timeout_seconds=config.train.maintenance_timeout_seconds
    ):
        if rank == 0:
            _save_checkpoint(
                output / "checkpoint_last.pt", model, optimizer, scheduler,
                maximum, config,
            )
    if distributed:
        torch.distributed.destroy_process_group(maintenance_group)
        torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if not args.dry_run:
        _maybe_relaunch(argv, args)
    train(args)


if __name__ == "__main__":
    main()
