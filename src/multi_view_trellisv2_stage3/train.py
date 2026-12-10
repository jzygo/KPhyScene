"""Fine-tune TRELLIS.2 stage3 texture flow with partial multi-view evidence."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
import gc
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
    __package__ = "multi_view_trellisv2_stage3"


_bootstrap_import()

from .config import ExperimentConfig, load_config, parse_gpu_ids, requires_blender_rgb, resolve_paths  # noqa: E402
from .model import PartialGeometryStage3  # noqa: E402
from multi_view_trellisv2_stage2.trellis import configure_sparse_backends  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--gpus", default=None, help="physical training GPU IDs, e.g. 0,1,2")
    parser.add_argument("--render-gpus", default=None,
                        help="physical RGB rendering GPU IDs, e.g. 6,7; overrides render.gpu_devices")
    parser.add_argument("--prepare-gpus", default=None,
                        help="physical frozen-model GPU IDs, e.g. 6,7; overrides preparation.gpu_devices")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--_ddp-child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _maybe_relaunch(argv: list[str] | None, args: argparse.Namespace) -> None:
    ids = [] if args.gpus is None else parse_gpu_ids(args.gpus)
    if len(ids) <= 1 or "RANK" in os.environ or args._ddp_child:
        if len(ids) == 1 and "RANK" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    child = list(sys.argv[1:] if argv is None else argv)
    child = [value for value in child if value != "--_ddp-child"] + ["--_ddp-child"]
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node", str(len(ids)), "-m", "multi_view_trellisv2_stage3.train", *child,
    ]
    raise SystemExit(subprocess.run(command, env=env, check=False).returncode)


def _override(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    for name in ("max_steps", "eval_every", "save_every", "device", "resume"):
        value = getattr(args, name)
        if value is not None:
            setattr(config.train, name, value)
    if args.render_gpus is not None:
        config.render.gpu_devices = args.render_gpus
    if getattr(args, "prepare_gpus", None) is not None:
        config.preparation.gpu_devices = args.prepare_gpus
    training = parse_gpu_ids(args.gpus) if args.gpus is not None else None
    if "RANK" in os.environ and training is not None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None or parse_gpu_ids(visible) != training:
            raise ValueError("Under torchrun, CUDA_VISIBLE_DEVICES must match --gpus in the same order")
    rendering = config.render.gpu_devices
    pre_rendered = not requires_blender_rgb(config)
    if rendering is None and not pre_rendered:
        raise ValueError("Specify --render-gpus or render.gpu_devices; RGB rendering no longer defaults to training GPUs")
    preparation = config.preparation.gpu_devices
    preparing = [] if preparation is None else parse_gpu_ids(preparation)
    config.preparation.gpu_devices = ",".join(preparing) if preparing else None
    if pre_rendered:
        rendering = []
    elif str(rendering).strip().lower() == "cpu":
        config.render.gpu_devices = "cpu"
        rendering = []
    else:
        rendering = parse_gpu_ids(rendering)
        config.render.gpu_devices = ",".join(rendering)
    if training is None and (rendering or preparing):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible:
            raise ValueError("Specify --gpus (or CUDA_VISIBLE_DEVICES) to keep training separate from render/preparation GPUs")
        training = parse_gpu_ids(visible)
    for first, second, names in (
        (training or [], rendering, "Training and rendering"),
        (training or [], preparing, "Training and preparation"),
        (rendering, preparing, "Rendering and preparation"),
    ):
        overlap = sorted(set(first).intersection(second))
        if overlap:
            raise ValueError(f"{names} GPUs must be disjoint; overlapping GPU IDs: {','.join(overlap)}")
    return config


def _distributed_state(requested: str, *, timeout_seconds: float = 600.0):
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
        backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world,
        timeout=timedelta(seconds=max(600.0, float(timeout_seconds))),
    )
    return rank, local_rank, world, device, True


def _seed_all(seed: int, rank: int) -> None:
    value = int(seed) + 100003 * int(rank)
    random.seed(value)
    np.random.seed(value % (2**32 - 1))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


@contextmanager
def _preserve_rng_state(device: torch.device):
    """Keep frozen preparation and evaluation out of the training RNG stream."""
    state = _capture_rng_state(device)
    try:
        yield
    finally:
        _restore_rng_state(state, device)


def _autocast(device: torch.device, precision: str):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(precision).lower())
    return torch.autocast("cuda", dtype=dtype) if device.type == "cuda" and dtype else nullcontext()


def _core(model: torch.nn.Module) -> PartialGeometryStage3:
    return model.module if isinstance(model, DistributedDataParallel) else model


def _lr_scale(update: int, warmup: int, maximum: int) -> float:
    warmup = min(max(0, warmup), maximum)
    if warmup and update < warmup:
        return min(1.0, float(update + 1) / warmup)
    progress = min(max((update - warmup) / max(maximum - warmup, 1), 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _save(
    path: Path, model: torch.nn.Module, optimizer: Any, scheduler: Any,
    step: int, config: ExperimentConfig, *, rng_states: list[dict[str, Any]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "model": _core(model).trainable_state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": config.to_dict(),
    }
    if rng_states is not None:
        payload["rng_states"] = rng_states
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _resume(
    path: str | None, model: torch.nn.Module, optimizer: Any, scheduler: Any,
    *, rank: int = 0, world_size: int = 1, device: torch.device | None = None,
) -> int:
    if not path:
        return 0
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    loaded = _core(model).load_trainable_state_dict(checkpoint.get("model", checkpoint))
    if not loaded:
        raise ValueError(f"resume checkpoint has no compatible parameters: {path}")
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    except (KeyError, TypeError, ValueError):
        pass
    rng_states = checkpoint.get("rng_states")
    if rng_states is not None:
        _restore_rng_state(rng_states[rank], device or torch.device("cpu"))
    return int(checkpoint.get("step", 0))


def _gather(local: dict[str, Any], distributed: bool) -> list[dict[str, Any]]:
    if not distributed:
        return [local]
    gathered: list[dict[str, Any] | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, local)
    return [value for value in gathered if value is not None]


def _start_preparation_pool(config: ExperimentConfig, rank: int, distributed: bool):
    """Only rank zero owns workers; broadcast startup failure as well as success."""
    if config.preparation.gpu_devices is None:
        return None, None
    pool = None
    result: list[Any] = [None]
    if rank == 0:
        try:
            from .preparation import PreparationPool

            pool = PreparationPool(config, gpu_ids=parse_gpu_ids(config.preparation.gpu_devices))
            result[0] = {"session_dir": str(pool.start())}
        except Exception as exc:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            result[0] = {"error": repr(exc)}
    if distributed:
        torch.distributed.broadcast_object_list(result, src=0)
    if "error" in result[0]:
        raise RuntimeError(f"preparation workers could not start: {result[0]['error']}")
    return pool, result[0]["session_dir"]


def _make_evaluation_context(
    config: ExperimentConfig, model: torch.nn.Module, device: torch.device, *, preparer,
):
    """Create frozen evaluation dependencies only when rank zero evaluates."""
    from .evaluation import Stage3Evaluator

    preparer.initialize()
    dataset = preparer.dataset
    dataset.rank = 0
    evaluator = Stage3Evaluator(
        _core(model), preparer.caches,
        shape_encoder=preparer.shape_encoder,
        texture_encoder=preparer.texture_encoder, device=device,
    )
    return dataset, evaluator


def _evaluate_step(config, model, device, source, output, completed, context):
    """Reuse inline preparation; async evaluation dependencies stay temporary."""
    preparer = None
    try:
        if context is None:
            from .prepared_data import BatchPreparer

            preparer = source.preparer
            if preparer is None:
                preparer = BatchPreparer(config, device=device)
                if source.session is None:
                    source.preparer = preparer
            context = _make_evaluation_context(config, model, device, preparer=preparer)
        dataset, evaluator = context
        try:
            sample = dataset.sample(completed, randomize_view_count=True, single_object=False,
                                   evaluation=True)
            evaluator.evaluate_scene(
                sample, output / "visualizations" / f"step_{completed:08d}",
                step=completed, max_objects=int(config.data.eval_max_objects),
            )
        finally:
            dataset.release_sample()
        return context if source.session is None else None
    finally:
        if source.session is not None and preparer is not None:
            preparer.close()


def _log_event(output: Path, event: str, step: int, started: float, run_started: float, *, error=None):
    record = {
        "event": event, "step": int(step), "seconds": time.perf_counter() - started,
        "elapsed_seconds": time.perf_counter() - run_started, "success": error is None,
    }
    if error is not None:
        record["error"] = error
    with (output / "training_events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def train(args: argparse.Namespace, *, config: ExperimentConfig | None = None) -> None:
    if config is None:
        config = resolve_paths(_override(load_config(args.config), args))
    if args.dry_run:
        print(json.dumps({
            "config": config.to_dict(),
            "target_preparation": (
                "online without persistent caches: official O-Voxel shape SLat plus textured-GLB PBR "
                "voxelization/texture SLat, with exact shared sparse coordinates"
            ),
        }, ensure_ascii=False, indent=2))
        return

    # A ready rank may reach backward while another rank is still preparing
    # its batch. Let the producer report its own timeout before NCCL aborts.
    rank, local_rank, world_size, device, distributed = _distributed_state(
        config.train.device, timeout_seconds=float(config.preparation.timeout_seconds) + 300.0,
    )
    if device.type != "cuda":
        raise RuntimeError("TRELLIS.2 sparse texture-flow fine-tuning requires CUDA")
    _seed_all(config.train.seed, rank)
    configure_sparse_backends(config)
    output = Path(config.paths.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config_resolved.json").write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    core = PartialGeometryStage3.from_config(
        config, device=device, load_weights=(not distributed or rank == 0)
    )
    model: torch.nn.Module = DistributedDataParallel(
        core, device_ids=[local_rank], broadcast_buffers=False
    ) if distributed else core
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config.train.learning_rate),
        weight_decay=float(config.train.weight_decay),
        betas=(float(config.train.adam_beta1), float(config.train.adam_beta2)),
    )
    maximum = int(config.train.max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda update: _lr_scale(update, int(config.train.warmup_steps), maximum),
    )
    start = _resume(
        config.train.resume, model, optimizer, scheduler,
        rank=rank, world_size=world_size, device=device,
    )
    configured_lr = float(config.train.learning_rate)
    current_lr = configured_lr * _lr_scale(start, int(config.train.warmup_steps), maximum)
    for group in optimizer.param_groups:
        group["lr"] = current_lr
        group["initial_lr"] = configured_lr
    scheduler.base_lrs = [configured_lr] * len(scheduler.base_lrs)
    scheduler.last_epoch = start
    scheduler._last_lr = [current_lr] * len(scheduler.base_lrs)
    evaluation_context = None
    scaler = torch.cuda.amp.GradScaler(enabled=str(config.train.precision).lower() == "fp16")
    log_handle = (output / "training_log.jsonl").open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    progress = tqdm(
        total=maximum, initial=start, desc="TRELLIS.2 stage3",
        dynamic_ncols=True, disable=rank != 0,
    )
    model.train()
    run_started = time.perf_counter()
    resources = ExitStack()
    try:
        from .preparation import BatchPreparationError, PreparedBatchSource

        pool, session_dir = _start_preparation_pool(config, rank, distributed)
        if pool is not None:
            resources.callback(pool.close)
        with _preserve_rng_state(device):
            source = resources.enter_context(PreparedBatchSource(
                config, rank=rank, device=device, start_step=start,
                max_steps=maximum, session_dir=session_dir,
            ))
        for step in range(start, maximum):
            step_started = time.perf_counter()
            prepared, error = None, None
            try:
                with _preserve_rng_state(device):
                    prepared = source.get(step)
            except BatchPreparationError as exc:
                error = f"rank {rank}: {exc}"
            # Agree before any rank enters DDP forward/backward.
            errors = [value["error"] for value in _gather({"error": error}, distributed)
                      if value["error"] is not None]
            if errors:
                prepared = None
                if rank == 0:
                    _log_event(output, "skipped_step", step + 1, step_started, run_started,
                               error=errors)
                    tqdm.write(f"[WARN] Skipping step {step + 1}: {'; '.join(errors)}")
                    progress.update(1)
                continue
            prepare_wait_seconds = time.perf_counter() - step_started
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.train.precision):
                raw = prepared.to_device(device)
                prediction = model(raw)
                if raw.prepared is None:
                    raise RuntimeError("stage3 DDP forward did not retain its flow target")
                loss = F.mse_loss(prediction.float(), raw.prepared.target_velocity.feats.float())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, float(config.train.gradient_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, float(config.train.gradient_clip))
                optimizer.step()
            scheduler.step()
            completed = step + 1
            local = dict(prepared.metrics)
            local.update({
                "loss": float(loss.detach()),
                "grad_norm": float(torch.as_tensor(grad_norm).detach()),
                "image_tokens": sum(len(tokens) for tokens in raw.prepared.condition.tokens),
                "timestep": float(raw.prepared.timestep.detach().mean()),
                "prepare_wait_seconds": prepare_wait_seconds,
            })
            metrics = _gather(local, distributed)
            if rank == 0:
                record = {
                    "step": completed,
                    "loss": float(np.mean([value["loss"] for value in metrics])),
                    "loss_per_rank": [value["loss"] for value in metrics],
                    "gradient_norm_per_rank": [value["grad_norm"] for value in metrics],
                    "view_count_per_rank": [value["views"] for value in metrics],
                    "condition_view_count_per_rank": [value["condition_views"] for value in metrics],
                    "image_tokens_per_rank": [value["image_tokens"] for value in metrics],
                    "timestep_per_rank": [value["timestep"] for value in metrics],
                    "scene_id_per_rank": [value["scene_id"] for value in metrics],
                    "object_id_per_rank": [value["object_id"] for value in metrics],
                    "material_policy_per_rank": [value["material_policy"] for value in metrics],
                    "texture_cache_contract_version": local.get("texture_cache_contract_version"),
                    "texture_tokens_per_rank": [value["tokens"] for value in metrics],
                    "shape_cache_hit_per_rank": [value["shape_cache_hit"] for value in metrics],
                    "texture_cache_hit_per_rank": [value["texture_cache_hit"] for value in metrics],
                    "target_seconds_per_rank": [value["target_seconds"] for value in metrics],
                    "data_seconds_per_rank": [value["data_seconds"] for value in metrics],
                    "prepare_wait_seconds_per_rank": [value["prepare_wait_seconds"] for value in metrics],
                    "prepared_cache_hit_per_rank": [bool(value.get("prepared_cache_hit", False)) for value in metrics],
                    "preparation_timing_per_rank": [value.get("preparation_timing", {}) for value in metrics],
                    "preparation_init_seconds_per_rank": [value.get("preparation_init_seconds", 0.) for value in metrics],
                    "stage3_resample_attempt_per_rank": [value.get("stage3_resample_attempt", 0) for value in metrics],
                    "rejected_scenes_per_rank": [value.get("rejected_scenes", []) for value in metrics],
                    "rgb_cache_per_rank": [value["rgb_cache"] for value in metrics],
                    "material_provenance_per_rank": [value["material_provenance"] for value in metrics],
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "scene_id": str(local["scene_id"]),
                    "object_id": str(local["object_id"]),
                    "mask_id": int(local["mask_id"]),
                    "target_cache_key": local["target_cache_key"],
                    "step_seconds": time.perf_counter() - step_started,
                    "elapsed_seconds": time.perf_counter() - run_started,
                }
                if completed == 1 or completed % max(1, int(config.train.log_every)) == 0:
                    if log_handle is None:
                        raise RuntimeError("rank-zero training log is not open")
                    log_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                progress.update(1)
                progress.set_postfix(
                    loss=f"{record['loss']:.6f}", tokens=local["tokens"],
                    target="cached" if local["texture_cache_hit"] else "built",
                )
            if completed % max(1, int(config.train.save_every)) == 0:
                rng_states = _gather(_capture_rng_state(device), distributed)
                if rank == 0:
                    save_started = time.perf_counter()
                    _save(output / f"checkpoint_{completed:08d}.pt", model, optimizer, scheduler,
                          completed, config, rng_states=rng_states)
                    _log_event(output, "checkpoint", completed, save_started, run_started)
            if completed % max(1, int(config.train.eval_every)) == 0:
                if rank == 0:
                    eval_started = time.perf_counter()
                    eval_error = None
                    try:
                        with _preserve_rng_state(device):
                            evaluation_context = _evaluate_step(
                                config, model, device, source, output, completed, evaluation_context,
                            )
                    except Exception as exc:
                        eval_error = repr(exc)
                        error = output / "visualizations" / f"step_{completed:08d}.error.txt"
                        error.parent.mkdir(parents=True, exist_ok=True)
                        error.write_text(eval_error, encoding="utf-8")
                    if session_dir is not None:
                        evaluation_context = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    _log_event(output, "evaluation", completed, eval_started, run_started, error=eval_error)
                if distributed:
                    torch.distributed.barrier()
                model.train()
    finally:
        try:
            resources.close()
        finally:
            progress.close()
            if log_handle is not None:
                log_handle.close()
    rng_states = _gather(_capture_rng_state(device), distributed)
    if rank == 0:
        save_started = time.perf_counter()
        _save(output / "checkpoint_last.pt", model, optimizer, scheduler,
              maximum, config, rng_states=rng_states)
        _log_event(output, "checkpoint_last", maximum, save_started, run_started)
    if distributed:
        torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    # Validate all physical device pools before launching workers or loading models.
    config = resolve_paths(_override(load_config(args.config), args))
    if not args.dry_run:
        _maybe_relaunch(argv, args)
    train(args, config=config)


if __name__ == "__main__":
    main()
