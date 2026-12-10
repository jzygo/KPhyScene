"""TRELLIS.2 stage-2 component, SparseTensor, and sampling adapters."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from multi_view_trellisv2_stage1.trellis import load_trellis_component

from .config import ExperimentConfig


def configure_sparse_backends(config: ExperimentConfig) -> None:
    """Select installed stage2 backends before TRELLIS imports sparse ops."""

    conv = str(config.data.sparse_conv_backend)
    attention = str(config.data.sparse_attention_backend)
    os.environ.setdefault("SPARSE_CONV_BACKEND", conv)
    os.environ.setdefault("SPARSE_ATTN_BACKEND", attention)
    root = str(Path(config.paths.trellis_root).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    # Configuration may already have been imported by another TRELLIS helper.
    try:
        from trellis2.modules.sparse import config as sparse_config

        sparse_config.set_conv_backend(conv)
        sparse_config.set_attn_backend(attention)
    except (ImportError, AttributeError, ModuleNotFoundError):
        pass


def sparse_module(config: ExperimentConfig):
    configure_sparse_backends(config)
    from trellis2.modules import sparse as sp

    return sp


@dataclass
class Stage2VisualizationComponents:
    shape_decoder: nn.Module
    ss_encoder: nn.Module
    ss_decoder: nn.Module


def load_stage2_flow(
    config: ExperimentConfig,
    *,
    device: torch.device | str,
    load_weights: bool = True,
) -> nn.Module:
    configure_sparse_backends(config)
    return load_trellis_component(
        config.paths.trellis_flow,
        trellis_root=config.paths.trellis_root,
        load_weights=load_weights,
        device=device,
        eval_mode=False,
        use_checkpoint=bool(config.model.gradient_checkpointing),
    )


def load_shape_encoder(
    config: ExperimentConfig, *, device: torch.device | str
) -> nn.Module:
    configure_sparse_backends(config)
    # FlexiDualGridVaeEncoder imports o_voxel at module import time.  Load it
    # through the conversion-only shim before models.__getattr__ reaches
    # fdg_vae; otherwise O-Voxel eagerly imports an unused, incompatible
    # FlexGEMM postprocess dependency in this environment.
    from .shape_cache import import_ovoxel_for_conversion

    import_ovoxel_for_conversion()
    encoder = load_trellis_component(
        config.paths.shape_encoder,
        trellis_root=config.paths.trellis_root,
        device=device,
    )
    encoder.requires_grad_(False).eval()
    return encoder


def load_visualization_components(
    config: ExperimentConfig, *, device: torch.device | str
) -> Stage2VisualizationComponents:
    configure_sparse_backends(config)
    from .shape_cache import import_ovoxel_for_conversion

    import_ovoxel_for_conversion()
    components = Stage2VisualizationComponents(
        shape_decoder=load_trellis_component(
            config.paths.shape_decoder,
            trellis_root=config.paths.trellis_root,
            device=device,
        ),
        ss_encoder=load_trellis_component(
            config.paths.ss_encoder,
            trellis_root=config.paths.trellis_root,
            device=device,
        ),
        ss_decoder=load_trellis_component(
            config.paths.ss_decoder,
            trellis_root=config.paths.trellis_root,
            device=device,
        ),
    )
    for component in (components.shape_decoder, components.ss_encoder, components.ss_decoder):
        component.requires_grad_(False).eval()
    if hasattr(components.shape_decoder, "set_resolution"):
        components.shape_decoder.set_resolution(int(config.data.shape_resolution))
    return components


def make_sparse_tensor(
    config: ExperimentConfig,
    coords: torch.Tensor,
    feats: torch.Tensor,
    *,
    batch_size: int = 1,
):
    """Construct a batched official SparseTensor from 3D or 4D coords."""

    sp = sparse_module(config)
    coordinates = torch.as_tensor(coords, device=feats.device, dtype=torch.int32)
    if coordinates.ndim != 2 or coordinates.shape[1] not in {3, 4}:
        raise ValueError("sparse coords must have shape [N,3] or [N,4]")
    if coordinates.shape[1] == 3:
        if int(batch_size) != 1:
            raise ValueError("3D coords imply batch_size=1")
        coordinates = torch.cat(
            [torch.zeros_like(coordinates[:, :1]), coordinates], dim=1
        )
    sparse = sp.SparseTensor(feats=feats, coords=coordinates)
    sparse._shape = torch.Size([int(batch_size), *feats.shape[1:]])
    return sparse


class PCOSSoftBiasedSparseCrossAttention(nn.Module):
    """Official sparse cross-attention with a per-context-token log bias.

    TRELLIS' sparse attention API handles variable query lengths but does not
    expose an additive mask.  Stage1's PCOS bias is preserved by running
    PyTorch fused SDPA per sparse batch item; no dense sparse-volume tensor is
    materialized and the original projection parameter names are unchanged.
    """

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        if getattr(original, "_type", None) != "cross":
            raise TypeError("only sparse cross-attention can be PCOS-adapted")
        self.channels = int(original.channels)
        self.head_dim = int(original.head_dim)
        self.ctx_channels = int(original.ctx_channels)
        self.num_heads = int(original.num_heads)
        self._type = "cross"
        self.attn_mode = "full"
        self.qk_rms_norm = bool(original.qk_rms_norm)
        self.to_q = original.to_q
        self.to_kv = original.to_kv
        self.to_out = original.to_out
        if self.qk_rms_norm:
            self.q_rms_norm = original.q_rms_norm
            self.k_rms_norm = original.k_rms_norm
        self.attention_bias: torch.Tensor | None = None

    def forward(self, x: Any, context: torch.Tensor) -> Any:
        if not torch.is_tensor(context) or context.ndim != 3:
            raise TypeError("PCOS sparse attention requires dense [B,L,D] context")
        query = x.replace(self.to_q(x.feats)).reshape(self.num_heads, self.head_dim)
        cache = getattr(self, "_inference_positive_kv", None)
        if self.training or torch.is_grad_enabled() or (cache is not None and cache["context"] is not context):
            cache = None
        cached = cache.get("kv") if cache is not None else None
        if cached is not None and cached[0] == query.dtype:
            key, value = cached[1:]
            cache["hits"] += 1
        else:
            kv = self.to_kv(context).reshape(
                context.shape[0], context.shape[1], 2, self.num_heads, self.head_dim
            )
            key, value = kv.unbind(dim=2)
            if self.qk_rms_norm:
                key = self.k_rms_norm(key)
            if cache is not None:
                cache["kv"] = (query.dtype, key, value)
                cache["loads"] += 1
        if self.qk_rms_norm:
            query = self.q_rms_norm(query)
        bias = self.attention_bias
        if bias is not None and tuple(bias.shape) != tuple(context.shape[:2]):
            raise ValueError(
                f"attention bias {tuple(bias.shape)} != context {tuple(context.shape[:2])}"
            )
        outputs: list[torch.Tensor] = []
        for batch_index, layout in enumerate(query.layout):
            q = query.feats[layout].transpose(0, 1).unsqueeze(0)
            k = key[batch_index].transpose(0, 1).unsqueeze(0)
            v = value[batch_index].transpose(0, 1).unsqueeze(0)
            mask = None
            if bias is not None:
                mask = bias[batch_index].to(device=q.device, dtype=q.dtype)[
                    None, None, None, :
                ]
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0
            )
            outputs.append(attended.squeeze(0).transpose(0, 1))
        features = torch.cat(outputs, dim=0).reshape(-1, self.channels)
        return x.replace(self.to_out(features))


@contextmanager
def inference_sparse_condition_cache(flow, context, statistics=None):
    """Cache the fixed positive context for one solve; CFG stays independent."""
    if flow.training or torch.is_grad_enabled():
        raise RuntimeError("Sparse conditioning cache requires eval and disabled gradients")
    modules = [m for m in flow.modules() if isinstance(m, PCOSSoftBiasedSparseCrossAttention)]
    previous = [getattr(m, "_inference_positive_kv", None) for m in modules]
    states = [dict(context=context, hits=0, loads=0) for _ in modules]
    try:
        for module, state in zip(modules, states):
            module._inference_positive_kv = state
        yield
    finally:
        if statistics is not None:
            for key in ("hits", "loads"):
                name = "stage2_positive_kv_" + key
                statistics[name] = statistics.get(name, 0) + sum(s[key] for s in states)
        for module, old in zip(modules, previous):
            if old is None:
                del module._inference_positive_kv
            else:
                module._inference_positive_kv = old


def enable_sparse_pcos_attention(flow: nn.Module) -> None:
    for block in getattr(flow, "blocks", ()):
        cross = getattr(block, "cross_attn", None)
        if cross is not None and not isinstance(
            cross, PCOSSoftBiasedSparseCrossAttention
        ):
            block.cross_attn = PCOSSoftBiasedSparseCrossAttention(cross)


def set_sparse_attention_bias(flow: nn.Module, bias: torch.Tensor | None) -> None:
    enable_sparse_pcos_attention(flow)
    for block in getattr(flow, "blocks", ()):
        cross = getattr(block, "cross_attn", None)
        if isinstance(cross, PCOSSoftBiasedSparseCrossAttention):
            cross.attention_bias = bias


def forward_sparse_flow(
    flow: nn.Module,
    latent: Any,
    timestep: torch.Tensor,
    condition: torch.Tensor,
    attention_bias: torch.Tensor | None,
):
    set_sparse_attention_bias(flow, attention_bias)
    return flow(latent, timestep, condition)


@torch.inference_mode()
def decoded_stage2_coords(
    config: ExperimentConfig,
    ss_encoder: nn.Module,
    ss_decoder: nn.Module,
    structure_occupancy: torch.Tensor,
    *,
    max_tokens: int | None = None,
) -> torch.Tensor:
    """Build inference coords exactly as TRELLIS.2 stage2 does.

    The 64^3 SS decoder output is max-pooled to the requested shape-flow
    resolution (32 for the 512 model), then only active ``[batch,x,y,z]``
    coordinates are retained.  Features are intentionally not created here;
    stage2 initializes one Gaussian 32-vector per returned coordinate.
    """

    occupancy = torch.as_tensor(structure_occupancy).float()
    latent = ss_encoder(occupancy, sample_posterior=False)
    decoded = ss_decoder(latent) > 0
    decoded_resolution = int(decoded.shape[-1])
    flow_resolution = int(config.data.flow_resolution)
    if decoded_resolution != flow_resolution:
        if decoded_resolution % flow_resolution != 0:
            raise ValueError(
                f"SS decoder resolution {decoded_resolution} is not divisible by "
                f"flow resolution {flow_resolution}"
            )
        ratio = decoded_resolution // flow_resolution
        decoded = F.max_pool3d(decoded.float(), ratio, ratio) > 0.5
    coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].to(torch.int32)
    if not len(coords):
        support = occupancy
        if int(support.shape[-1]) != flow_resolution:
            ratio = int(support.shape[-1]) // flow_resolution
            support = F.max_pool3d(support, ratio, ratio)
        coords = torch.argwhere(support > 0)[:, [0, 2, 3, 4]].to(torch.int32)
    if not len(coords):
        raise ValueError("input geometry produced no stage2 structure coordinates")
    limit = int(max_tokens or config.data.max_shape_tokens)
    if len(coords) > limit:
        # Stable spatial coverage, rather than taking one lexicographic corner.
        selection = torch.linspace(
            0, len(coords) - 1, steps=limit, device=coords.device
        ).round().long()
        coords = coords[selection]
    return coords


@torch.inference_mode()
def euler_sample_sparse(
    flow_call: Any,
    noise: Any,
    *,
    steps: int,
    sigma_min: float,
):
    """Official direction (t=1 -> 0) Euler integration for SparseTensor flow."""

    del sigma_min  # The trained vector field already incorporates this value.
    sample = noise
    times = torch.linspace(1.0, 0.0, int(steps) + 1, device=noise.device)
    for index in range(int(steps)):
        current = times[index]
        next_time = times[index + 1]
        timestep = current.expand(sample.shape[0]) * 1000.0
        velocity = flow_call(sample, timestep)
        sample = sample + velocity * (next_time - current)
    return sample


__all__ = [
    "PCOSSoftBiasedSparseCrossAttention", "Stage2VisualizationComponents",
    "configure_sparse_backends", "decoded_stage2_coords",
    "enable_sparse_pcos_attention", "euler_sample_sparse", "forward_sparse_flow",
    "load_shape_encoder", "load_stage2_flow", "load_visualization_components",
    "make_sparse_tensor", "set_sparse_attention_bias", "sparse_module",
]
