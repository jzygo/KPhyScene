"""Full TRELLIS.2 stage-1 fine-tuning entry point.

Example (three GPUs)::

    PYTHONPATH=src python -m multi_view_trellisv2_stage1.train \
      --config src/multi_view_trellisv2_stage1/config.yaml --gpus 0,1,2

``--gpus`` is handled here rather than by a shell wrapper so the same command
works from an IDE and from a batch job.  A training step samples the view
bucket selected by its step index, prepares one foreground object, and runs
the unchanged TRELLIS flow-matching objective with the partial-geometry
source.  Cycling objects one at a time bounds the 1.3B flow activation peak;
all scene objects are visited over subsequent steps.
"""

from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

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
    # ``python path/to/train.py`` (and the torchrun child launched below)
    # otherwise has no package context, making the relative imports fail even
    # though ``src`` is on ``sys.path``.
    __package__ = "multi_view_trellisv2_stage1"


_bootstrap_import()

from .conditioning import (  # noqa: E402
    build_grid_evidence,
    object_occupancies,
    object_visual_evidence,
)
from .config import ExperimentConfig, load_config, resolve_paths  # noqa: E402
from .dataset import Stage1Dataset  # noqa: E402
from .evaluation import evaluate_scene  # noqa: E402
from .model import PartialGeometryStage1, RawFlowBatch  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.yaml")),
        help="YAML experiment configuration",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="comma-separated physical GPU IDs, e.g. 0,1,2",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--dry-run", action="store_true", help="parse config and print it without loading checkpoints")
    parser.add_argument("--_ddp-child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _gpu_ids(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _maybe_relaunch(argv: list[str] | None, args: argparse.Namespace) -> None:
    """Launch torchrun once when the user supplied multiple GPU IDs."""

    ids = _gpu_ids(args.gpus)
    if len(ids) <= 1 or "RANK" in os.environ or args._ddp_child:
        # A user-supplied single ID should win over a stale inherited mask;
        # an externally launched DDP job owns its environment already.
        if len(ids) == 1 and "RANK" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    # Direct-file launches add src to this process's sys.path. Propagate it
    # explicitly so torchrun workers can also import the package.
    source_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (source_root, env.get("PYTHONPATH")) if part
    )
    child_argv = list(sys.argv[1:] if argv is None else argv)
    child_argv = [item for item in child_argv if item != "--_ddp-child"]
    child_argv.append("--_ddp-child")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(len(ids)),
        "-m",
        "multi_view_trellisv2_stage1.train",
        *child_argv,
    ]
    completed = subprocess.run(command, env=env, check=False)
    raise SystemExit(completed.returncode)


def _distributed_state(
    requested_device: str | None = None,
) -> tuple[int, int, int, torch.device, bool]:
    requested = str(requested_device or "auto").lower()
    use_cuda = torch.cuda.is_available() and requested not in {"cpu", "mps"}
    if "RANK" not in os.environ:
        if use_cuda:
            return 0, 0, 1, torch.device("cuda", 0), False
        return 0, 0, 1, torch.device("cpu"), False
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    backend = "nccl" if use_cuda else "gloo"
    torch.distributed.init_process_group(backend=backend)
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, local_rank, world, device, True


def _seed_all(seed: int, rank: int) -> None:
    value = int(seed) + int(rank) * 9176
    random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _broadcast_module_state(module: torch.nn.Module, *, distributed: bool) -> None:
    """Broadcast an unregistered module (the frozen SS VAE) from rank zero.

    ``PartialGeometryStage1`` deliberately keeps its encoder/decoder out of
    the ``nn.Module`` tree so DDP and fine-tuning checkpoints do not duplicate
    their large frozen weights.  Consequently DDP's constructor cannot sync
    them.  Rank zero loads the safetensors files; peers instantiate from the
    small JSON architecture and receive each state tensor through this helper.
    """

    if not distributed:
        return
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("distributed module-state broadcast requested before process-group init")
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            if not torch.is_tensor(tensor):
                raise TypeError(f"module state entry {name!r} is not a tensor")
            torch.distributed.broadcast(tensor, src=0)


def _override_config(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    if args.max_steps is not None:
        config.train.max_steps = int(args.max_steps)
    if args.eval_every is not None:
        config.train.eval_every = max(1, int(args.eval_every))
    if args.save_every is not None:
        config.train.save_every = max(1, int(args.save_every))
    if args.device is not None:
        config.train.device = str(args.device)
    if args.resume is not None:
        config.train.resume = str(args.resume)
    return config


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: ExperimentConfig,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    core = model.module if isinstance(model, DistributedDataParallel) else model
    # Frozen TRELLIS SS encoder/decoder are reloaded from their configured
    # prefixes; keeping them out of the run checkpoint avoids duplicating
    # hundreds of MB on every periodic save.
    model_state = (
        core.trainable_state_dict()
        if hasattr(core, "trainable_state_dict")
        else core.state_dict()
    )
    from multi_view_trellisv2_common.gt_geometry import GEOMETRY_CONTRACT

    state = {
        "geometry_rebase": GEOMETRY_CONTRACT,
        "step": int(step),
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "optimizer_param_names": _optimizer_parameter_names(core, optimizer),
        "config": config.to_dict(),
        "rng_state": torch.get_rng_state(),
    }
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(state, path)


def _optimizer_parameter_names(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> list[list[str]]:
    """Record parameter names in optimizer-group order for partial resume."""

    names_by_id = {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    groups: list[list[str]] = []
    for group in optimizer.param_groups:
        try:
            groups.append([names_by_id[id(parameter)] for parameter in group["params"]])
        except KeyError as exc:
            raise RuntimeError("optimizer contains a parameter outside the model") from exc
    return groups


def _load_matching_model_state(
    target: torch.nn.Module,
    state: dict[str, Any],
) -> list[str]:
    """Restore only same-name, same-shape model tensors."""

    if hasattr(target, "load_trainable_state_dict"):
        return list(target.load_trainable_state_dict(state))
    current = target.state_dict()
    matching = {
        name: value
        for name, value in state.items()
        if name in current
        and torch.is_tensor(value)
        and torch.is_tensor(current[name])
        and tuple(value.shape) == tuple(current[name].shape)
    }
    target.load_state_dict(matching, strict=False)
    return list(matching)


def _checkpoint_optimizer_names(
    payload: dict[str, Any],
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
) -> list[list[str]] | None:
    """Read saved optimizer names, deriving them for legacy checkpoints."""

    group_sizes = [len(group.get("params", ())) for group in optimizer_state.get("param_groups", ())]
    named_groups = payload.get("optimizer_param_names")
    if (
        isinstance(named_groups, list)
        and len(named_groups) == len(group_sizes)
        and all(isinstance(group, list) for group in named_groups)
        and [len(group) for group in named_groups] == group_sizes
        and all(isinstance(name, str) for group in named_groups for name in group)
    ):
        return named_groups

    # Old stage-1 checkpoints did not save names.  Both their model state and
    # AdamW parameter group were produced from ``named_parameters()`` order,
    # so this preserves every unambiguous matching entry.
    names = [name for name, value in model_state.items() if torch.is_tensor(value)]
    if len(names) != sum(group_sizes):
        return None
    groups: list[list[str]] = []
    offset = 0
    for size in group_sizes:
        groups.append(names[offset : offset + size])
        offset += size
    return groups


def _load_matching_optimizer_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
    model_state: dict[str, Any],
    loaded_names: set[str] | None = None,
) -> list[str]:
    """Restore Adam state only for same-name, same-shape trainable tensors."""

    saved = payload.get("optimizer")
    if not isinstance(saved, dict):
        return []
    saved_names = _checkpoint_optimizer_names(payload, model_state, saved)
    if saved_names is None:
        return []
    current = optimizer.state_dict()
    current_names = _optimizer_parameter_names(model, optimizer)
    if len(current_names) != len(current["param_groups"]):
        return []
    current_ids_by_name = {
        name: parameter_id
        for names, group in zip(current_names, current["param_groups"])
        for name, parameter_id in zip(names, group["params"])
    }
    current_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    restored = copy.deepcopy(current)
    restored["state"] = {}
    restored_names: list[str] = []
    for names, group in zip(saved_names, saved.get("param_groups", ())):
        for name, saved_id in zip(names, group.get("params", ())):
            if loaded_names is not None and name not in loaded_names:
                continue
            parameter = current_parameters.get(name)
            saved_parameter = model_state.get(name)
            saved_state = saved.get("state", {}).get(saved_id)
            if (
                parameter is None
                or not torch.is_tensor(saved_parameter)
                or tuple(saved_parameter.shape) != tuple(parameter.shape)
                or not isinstance(saved_state, dict)
            ):
                continue
            compatible = all(
                not torch.is_tensor(value)
                or value.ndim == 0
                or tuple(value.shape) == tuple(parameter.shape)
                for value in saved_state.values()
            )
            if not compatible:
                continue
            restored["state"][current_ids_by_name[name]] = copy.deepcopy(saved_state)
            restored_names.append(name)
    optimizer.load_state_dict(restored)
    return restored_names


def _load_resume(
    path: str | None,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    learning_rate: float | None = None,
) -> int:
    if not path:
        return 0
    payload = torch.load(str(path), map_location="cpu")
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError("resume checkpoint must contain a model state dictionary")
    target = model.module if isinstance(model, DistributedDataParallel) else model
    loaded_model = _load_matching_model_state(target, state)
    loaded_optimizer: list[str] = []
    if isinstance(payload, dict):
        loaded_optimizer = _load_matching_optimizer_state(
            target, optimizer, payload, state, set(loaded_model)
        )
    if scheduler is not None and isinstance(payload, dict) and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if learning_rate is not None:
        # Keep the resume position/scheduler progress, but make the learning
        # rate an explicit property of the current config rather than the
        # checkpoint's scheduler metadata.
        configured_learning_rate = float(learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = configured_learning_rate
            group["initial_lr"] = configured_learning_rate
        if scheduler is not None:
            scheduler.base_lrs = [
                configured_learning_rate for _ in scheduler.base_lrs
            ]
            scheduler._last_lr = [
                configured_learning_rate for _ in scheduler._last_lr
            ]
    print(
        f"resumed {len(loaded_model)} model tensors and "
        f"{len(loaded_optimizer)} optimizer states from {path}; "
        "unmatched tensors retain their current initialization"
    )
    return int(payload.get("step", 0)) if isinstance(payload, dict) else 0


def _prepare_training_log(path: Path, *, start_step: int) -> None:
    """Create a clean JSONL log, preserving valid resumed steps only."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if start_step <= 0 or not path.exists():
        path.write_text("", encoding="utf-8")
        return

    retained: list[str] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            record_step = int(record["step"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid training log record at {path}:{line_number}"
            ) from exc
        if record_step <= int(start_step):
            retained.append(json.dumps(record, ensure_ascii=False))
    payload = "\n".join(retained)
    path.write_text(payload + ("\n" if payload else ""), encoding="utf-8")


def _gather_step_metrics(
    *,
    loss: torch.Tensor,
    view_count: int,
    object_count: int,
    resample_attempt: int,
    grad_norm: torch.Tensor | float,
    device: torch.device,
    distributed: bool,
    is_front3d: bool = False,
    source_view_index: int = -1,
) -> list[dict[str, int | float]]:
    """Gather compact numeric metrics from every DDP rank."""

    values = torch.tensor(
        [
            float(loss.detach()),
            float(view_count),
            float(object_count),
            float(resample_attempt),
            float(torch.as_tensor(grad_norm).detach()),
            float(is_front3d),
            float(source_view_index),
        ],
        dtype=torch.float64,
        device=device,
    )
    if distributed:
        gathered = [torch.empty_like(values) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered, values)
    else:
        gathered = [values]
    return [
        {
            "rank": rank_index,
            "loss": float(item[0].item()),
            "view_count": int(item[1].item()),
            "object_count": int(item[2].item()),
            "resample_attempt": int(item[3].item()),
            "gradient_norm": float(item[4].item()),
            "is_front3d": int(item[5].item()),
            "source_view_index": int(item[6].item()),
        }
        for rank_index, item in enumerate(gathered)
    ]


def _step_log_record(
    *,
    completed_step: int,
    rank_metrics: list[dict[str, int | float]],
    sample: Any,
    selected_object: Any,
    learning_rate: float,
    step_seconds: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Build the stable, plotting-friendly JSON record written each step."""

    losses = [float(item["loss"]) for item in rank_metrics]
    views = [int(item["view_count"]) for item in rank_metrics]
    objects = [int(item["object_count"]) for item in rank_metrics]
    attempts = [int(item["resample_attempt"]) for item in rank_metrics]
    gradient_norms = [float(item["gradient_norm"]) for item in rank_metrics]
    front3d = [bool(item.get("is_front3d", False)) for item in rank_metrics]
    sources = ["3DFRONT" if value else "formal" for value in front3d]
    source_views = [
        int(item["source_view_index"]) if int(item.get("source_view_index", -1)) >= 0 else None
        for item in rank_metrics
    ]
    losses_by_source = {
        source: sum(loss for loss, current in zip(losses, sources) if current == source) / sources.count(source)
        for source in sorted(set(sources))
    }
    metadata = getattr(sample, "metadata", {}) or {}
    return {
        "step": int(completed_step),
        "loss": sum(losses) / len(losses),
        "loss_function": "mse_flow_matching",
        "view_count": views[0],
        "object_count": objects[0],
        "learning_rate": float(learning_rate),
        "gradient_norm": sum(gradient_norms) / len(gradient_norms),
        "step_seconds": float(step_seconds),
        "elapsed_seconds": float(elapsed_seconds),
        "world_size": len(rank_metrics),
        "scene_id": str(sample.scene_id),
        "subset": str(getattr(sample, "subset", "")),
        "data_source": sources[0],
        "is_front3d": front3d[0],
        "selected_view_indices": [int(value) for value in getattr(sample, "view_indices", ())],
        "source_view_index": source_views[0],
        "front3d_probability": float(metadata.get("front3d_probability", 0.0)),
        "data_source_per_rank": sources,
        "source_view_index_per_rank": source_views,
        "front3d_rank_count": sum(front3d),
        "front3d_fraction": sum(front3d) / len(front3d),
        "loss_by_data_source": losses_by_source,
        "selected_object_id": str(selected_object.object_id),
        "selected_mask_id": int(selected_object.mask_id),
        "loss_per_rank": losses,
        "view_count_per_rank": views,
        "object_count_per_rank": objects,
        "resample_attempt_per_rank": attempts,
        "gradient_norm_per_rank": gradient_norms,
    }


def _build_object_batch(core: PartialGeometryStage1, obj: Any, device: torch.device):
    full_occ, partial_occ = object_occupancies(
        obj,
        resolution=int(core.config.data.voxel_resolution),
        bound=0.5,
        device=device,
    )
    grid, visible = build_grid_evidence(
        obj,
        grid_size=int(core.config.model.grid_size),
        feature_dim=int(core.config.model.dino_feature_dim),
        device=device,
    )
    visual_features, visual_cameras = object_visual_evidence(obj, device=device)
    # Keep aggregation inside ``model(...)``.  ``GridFeatureAggregator`` is a
    # trainable submodule; invoking ``core.prepare_flow_batch`` here would run
    # it outside DistributedDataParallel and leave its gradients unsynchronised
    # across ranks.  The raw record is populated with its prepared tensors by
    # ``PartialGeometryStage1.forward``.
    return RawFlowBatch(
        full_occupancy=full_occ,
        partial_occupancy=partial_occ,
        view_features=grid,
        visible=visible,
        known_free=(
            None if getattr(obj, "known_free", None) is None
            else obj.known_free.to(device=device)
        ),
        visual_features=visual_features,
        visual_cameras=visual_cameras,
    )


def train(args: argparse.Namespace) -> None:
    config = resolve_paths(_override_config(load_config(args.config), args))
    if args.dry_run:
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return
    rank, local_rank, world, device, distributed = _distributed_state(
        config.train.device
    )
    _seed_all(config.train.seed, rank)
    if config.train.device not in {"", "auto"}:
        requested = torch.device(config.train.device)
        if requested.type == "cuda" and distributed:
            device = torch.device("cuda", local_rank)
        else:
            device = requested
    if rank == 0:
        Path(config.paths.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(config.paths.output_dir) / "config_resolved.json").write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Loading the 1.3B flow and frozen SS VAE independently on every rank is
    # needlessly expensive (and can exhaust shared filesystem bandwidth).
    # Rank zero reads safetensors; peers construct the same architecture from
    # JSON and receive the frozen VAE state below.  DDP itself broadcasts the
    # registered trainable flow/adapter parameters during construction.
    load_weights = (not distributed) or rank == 0
    core = PartialGeometryStage1.from_config(
        config,
        device=device,
        load_weights=load_weights,
    )
    if distributed:
        _broadcast_module_state(core.encoder, distributed=True)
        _broadcast_module_state(core.decoder, distributed=True)
    if distributed:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model: torch.nn.Module = DistributedDataParallel(
            core, gradient_as_bucket_view=True, **ddp_kwargs
        )
    else:
        model = core
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config.train.learning_rate),
        weight_decay=float(config.train.weight_decay),
        fused=device.type == "cuda",
    )
    warmup = max(0, int(config.train.warmup_steps))

    def lr_scale(update: int) -> float:
        if warmup <= 0:
            return 1.0
        return min(1.0, float(update + 1) / float(warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)
    start_step = _load_resume(
        config.train.resume,
        model,
        optimizer,
        scheduler,
        learning_rate=float(config.train.learning_rate),
    )
    dataset = Stage1Dataset(config, device=device, rank=rank)
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and config.train.precision == "fp16"
    )
    core_model = model.module if isinstance(model, DistributedDataParallel) else model
    model.train()
    maximum_steps = int(config.train.max_steps)
    training_log_path = Path(config.paths.output_dir) / "training_log.jsonl"
    if rank == 0:
        _prepare_training_log(training_log_path, start_step=start_step)
    progress = tqdm(
        total=maximum_steps,
        initial=start_step,
        desc="training",
        unit="step",
        dynamic_ncols=True,
        disable=rank != 0,
    )
    training_log = (
        training_log_path.open("a", encoding="utf-8", buffering=1)
        if rank == 0
        else None
    )
    run_started = time.perf_counter()
    try:
        for step in range(start_step, maximum_steps):
            step_started = time.perf_counter()
            # Release gradients before the frozen DA3/data-preparation peak.
            optimizer.zero_grad(set_to_none=True)
            # Select the data source independently on each rank. Formal data
            # keeps the 1/2/4/8/16 schedule; FRONT draws always use one view.
            sample = dataset.sample(step, mix_front3d=True)
            if not sample.objects:
                raise RuntimeError("stage-1 dataset returned an empty object list")
            # The draw carries one usable object per step (seeded uniform
            # choice among usable candidates); the modulo keeps the indexing
            # valid for full-scene draws as well.
            obj = sample.objects[step % len(sample.objects)]
            step_learning_rate = float(optimizer.param_groups[0]["lr"])
            with _autocast_context(device, config.train.precision):
                raw_batch = _build_object_batch(core_model, obj, device)
                # Go through the DDP wrapper.  Calling core_model.loss directly
                # would leave each rank with independent gradients.
                prediction = model(raw_batch)
                flow_batch = raw_batch.prepared
                if flow_batch is None:
                    raise RuntimeError("stage-1 forward did not prepare the raw flow batch")
                loss = F.mse_loss(prediction.float(), flow_batch.target.float())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, float(config.train.gradient_clip)
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, float(config.train.gradient_clip)
                )
                optimizer.step()
                scheduler.step()

            completed_step = step + 1
            step_seconds = time.perf_counter() - step_started
            rank_metrics = _gather_step_metrics(
                loss=loss,
                view_count=len(sample.view_indices),
                object_count=len(sample.objects),
                resample_attempt=int(sample.metadata.get("stage1_resample_attempt", 0)),
                grad_norm=grad_norm,
                device=device,
                distributed=distributed,
                is_front3d=sample.subset == "3DFRONT",
                source_view_index=int(sample.metadata.get("source_view_index", -1)),
            )
            if rank == 0:
                record = _step_log_record(
                    completed_step=completed_step,
                    rank_metrics=rank_metrics,
                    sample=sample,
                    selected_object=obj,
                    learning_rate=step_learning_rate,
                    step_seconds=step_seconds,
                    elapsed_seconds=time.perf_counter() - run_started,
                )
                if training_log is None:
                    raise RuntimeError("rank zero training log was not opened")
                training_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                progress.set_postfix(
                    loss=f"{record['loss']:.6f}",
                    views="/".join(str(value) for value in record["view_count_per_rank"]),
                    objects="/".join(str(value) for value in record["object_count_per_rank"]),
                    front3d=f"{record['front3d_rank_count']}/{record['world_size']}",
                )
                progress.update(1)

            # No training tensors are needed by checkpointing or evaluation.
            # In particular, do not retain the dense view grids/conditions
            # while preparing the next scene or the evaluation scene.
            del raw_batch, flow_batch, prediction, loss, grad_norm, obj, sample
            optimizer.zero_grad(set_to_none=True)

            if rank == 0 and completed_step % max(1, int(config.train.save_every)) == 0:
                _save_checkpoint(
                    Path(config.paths.output_dir) / f"checkpoint_{completed_step:08d}.pt",
                    model,
                    optimizer,
                    completed_step,
                    config,
                    scheduler,
                )
            if completed_step % max(1, int(config.train.eval_every)) == 0:
                if rank == 0:
                    try:
                        eval_sample = dataset.sample(
                            completed_step,
                            evaluation=True,
                            randomize_view_count=True,
                            # Visual evaluation inspects every usable object of
                            # the scene, unlike the single-object training draw.
                            single_object=False,
                        )
                        eval_records = evaluate_scene(
                            core_model,
                            eval_sample,
                            Path(config.paths.output_dir) / "visualizations" / f"step_{completed_step:08d}",
                            device=device,
                            steps=int(config.model.denoise_steps),
                            step=completed_step,
                        )
                        with (Path(config.paths.output_dir) / "evaluation_log.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps({
                                "step": completed_step,
                                "scene_id": eval_sample.scene_id,
                                "data_source": eval_sample.metadata.get("data_source", eval_sample.subset),
                                "subset": eval_sample.subset,
                                "view_count": len(eval_sample.view_indices),
                                "source_view_index": eval_sample.metadata.get("source_view_index", -1),
                                "front3d_probability": config.train.eval_front3d_probability,
                                "object_count": len(eval_records),
                                "geometry_rebase": eval_sample.metadata.get("geometry_rebase"),
                            }) + "\n")
                        del eval_sample, eval_records
                    except Exception as exc:
                        # Evaluation must not silently alter training state; retain
                        # a short error record and continue to the next checkpoint.
                        (Path(config.paths.output_dir) / "visualizations").mkdir(parents=True, exist_ok=True)
                        (Path(config.paths.output_dir) / "visualizations" / f"step_{completed_step:08d}.error.txt").write_text(
                            repr(exc), encoding="utf-8"
                        )
                if distributed:
                    torch.distributed.barrier()
                model.train()
    finally:
        progress.close()
        if training_log is not None:
            training_log.close()
        if dataset._front3d_source is not None:
            dataset._front3d_source.close()
    if rank == 0:
        _save_checkpoint(
            Path(config.paths.output_dir) / "checkpoint_last.pt",
            model,
            optimizer,
            int(config.train.max_steps),
            config,
            scheduler,
        )
    if distributed:
        torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if not args.dry_run:
        _maybe_relaunch(argv, args)
    train(args)


if __name__ == "__main__":
    main()
