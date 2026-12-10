"""Ours stage2 inference."""
from __future__ import annotations
from typing import Any, Sequence
from contextlib import nullcontext
import copy
from pipeline.config import PipelineConfig
from pipeline.runtime.timing import _InferenceTimer
from .model_utils import _chunks, _autocast, _release_cuda, _load_checkpoint_into, _batched_grid_evidence, _batched_visual_evidence, _sparse_cfg_rescale, _checkpoint_initialization

def _sample_stage2(model: Any, objects: Sequence[Any], device: Any, steps: int, *, cache_statistics=None):
    import torch
    from multi_view_trellisv2_stage2.trellis import make_sparse_tensor

    coords = []
    for batch_index, obj in enumerate(objects):
        xyz = torch.as_tensor(obj.stage2_coords, device=device, dtype=torch.int32)
        coords.append(
            torch.cat(
                [torch.full_like(xyz[:, :1], batch_index), xyz], dim=1
            )
        )
    coords4 = torch.cat(coords, dim=0)
    noise = torch.randn((len(coords4), 32), device=device, dtype=torch.float32)
    sample = make_sparse_tensor(
        model.config, coords4, noise, batch_size=len(objects)
    )
    grids, visible = _batched_grid_evidence(model, objects, device)
    visual, cameras = _batched_visual_evidence(objects, device)
    condition = model.prepare_condition(
        grids,
        visible,
        visual,
        cameras,
        batch_size=len(objects),
        apply_dropout=False,
    )
    rescale_t = float(getattr(model.config.model, "rescale_t", 3.0))
    raw = torch.linspace(1.0, 0.0, int(steps) + 1, device=device)
    # Preserve CUDA's original FP32 schedule, but transfer it only once.
    # float(cuda_scalar) otherwise fences the stream twice per denoise step.
    times = (rescale_t * raw / (1.0 + (rescale_t - 1.0) * raw)).tolist()
    interval = tuple(getattr(model.config.model, "guidance_interval", (0.6, 1.0)))
    strength = float(getattr(model.config.model, "guidance_strength", 1.0))
    from multi_view_trellisv2_stage2.trellis import inference_sparse_condition_cache
    cache_scope = (inference_sparse_condition_cache(model.flow, condition.combined, cache_statistics)
                   if cache_statistics is not None else nullcontext())
    with cache_scope:
        for index in range(int(steps)):
            current = float(times[index])
            previous = float(times[index + 1])
            timestep = torch.full(
                (len(objects),), current * 1000.0, device=device, dtype=torch.float32
            )
            positive = model.forward_denoise(sample, timestep, condition)
            velocity = positive
            if strength != 1.0 and float(interval[0]) <= current <= float(interval[1]):
                negative = model.forward_denoise(
                    sample, timestep, condition, unconditional=True
                )
                velocity = positive * strength + negative * (1.0 - strength)
                velocity = _sparse_cfg_rescale(model, sample, positive, velocity, current)
            sample = sample - (current - previous) * velocity
    return model.denormalize_sparse(sample)


def _run_stage2(
    config: PipelineConfig,
    stage2_config: Any,
    objects: Sequence[Any],
    device: Any,
    inference_timer: _InferenceTimer | None = None,
    *, model_cache=None,
) -> tuple[list[Any], dict[str, Any]]:
    import torch
    from multi_view_trellisv2_stage2.model import PartialGeometryStage2

    def load_model():
        with _checkpoint_initialization():
            model = PartialGeometryStage2.from_config(stage2_config, device=device, load_weights=False)
        checkpoint = _load_checkpoint_into(model, config.paths.stage2_checkpoint)
        return model.eval(), checkpoint
    model, checkpoint = (model_cache.get("stage2:" + str(config.paths.stage2_checkpoint), load_model)
                         if model_cache is not None else load_model())
    outputs: list[Any] = []
    for object_batch in _chunks(objects, config.inference.instance_batch_size):
        timer_context = (
            inference_timer.measure("stage2")
            if inference_timer is not None
            else nullcontext()
        )
        with timer_context, torch.inference_mode(), _autocast(
            device, stage2_config.train.precision
        ):
            generated = _sample_stage2(
                model, object_batch, device, int(config.inference.stage2_steps),
                cache_statistics=model_cache.accelerations if model_cache is not None and model_cache.resident else None,
            )
        for batch_index, obj in enumerate(object_batch):
            selected = generated.coords[:, 0].long() == batch_index
            item = copy.copy(obj)
            item.shape_coords = generated.coords[selected, 1:].detach().cpu().to(torch.int32)
            item.shape_feats = generated.feats[selected].detach().cpu().float()
            outputs.append(item)
        del generated
    del model
    if model_cache is None or not model_cache.resident:
        _release_cuda()
    return outputs, checkpoint
