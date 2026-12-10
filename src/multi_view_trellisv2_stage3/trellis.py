"""Official TRELLIS.2 texture-flow and VAE component adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.utils.checkpoint  # registers torch.utils.checkpoint for TRELLIS blocks
from torch import nn

from multi_view_trellisv2_stage1.trellis import load_trellis_component
from multi_view_trellisv2_stage2.shape_cache import import_ovoxel_for_conversion
from multi_view_trellisv2_stage2.trellis import (
    configure_sparse_backends,
    make_sparse_tensor,
)

from .config import ExperimentConfig, PathsConfig


def _load(
    config: ExperimentConfig,
    path: str,
    device: torch.device | str,
    *,
    train: bool = False,
    load_weights: bool = True,
) -> nn.Module:
    configure_sparse_backends(config)
    import_ovoxel_for_conversion()
    kwargs = {"use_checkpoint": bool(config.model.gradient_checkpointing)} if train else {}
    model = load_trellis_component(
        path,
        trellis_root=config.paths.trellis_root,
        device=device,
        eval_mode=not train,
        load_weights=load_weights,
        **kwargs,
    )
    if not train:
        model.requires_grad_(False).eval()
    return model


def load_texture_flow(
    config: ExperimentConfig,
    *,
    device: torch.device | str,
    load_weights: bool = True,
) -> nn.Module:
    path = config.paths.trellis_flow
    if path is None:
        path = PathsConfig.trellis_flow
        load_weights = False
    return _load(config, path, device, train=True, load_weights=load_weights)


def load_shape_encoder(config: ExperimentConfig, *, device: torch.device | str) -> nn.Module:
    return _load(config, config.paths.shape_encoder, device)


def load_texture_encoder(config: ExperimentConfig, *, device: torch.device | str) -> nn.Module:
    return _load(config, config.paths.texture_encoder, device)


@dataclass
class Stage3VisualizationComponents:
    shape_decoder: nn.Module
    texture_decoder: nn.Module


def load_shape_decoder(
    config: ExperimentConfig, *, device: torch.device | str
) -> nn.Module:
    """Load only the shape VAE decoder needed for geometry-only export."""

    decoder = _load(config, config.paths.shape_decoder, device)
    if hasattr(decoder, "set_resolution"):
        decoder.set_resolution(int(config.data.shape_resolution))
    return decoder


def load_visualization_components(
    config: ExperimentConfig, *, device: torch.device | str
) -> Stage3VisualizationComponents:
    components = Stage3VisualizationComponents(
        shape_decoder=load_shape_decoder(config, device=device),
        texture_decoder=_load(config, config.paths.texture_decoder, device),
    )
    return components


def forward_texture_flow(
    flow: nn.Module,
    latent: Any,
    timestep: torch.Tensor,
    condition: torch.Tensor | list[torch.Tensor],
    shape_condition: Any,
):
    """Official texture call: ``flow(x, t, image, concat_cond=shape)``."""

    if not torch.equal(latent.coords, shape_condition.coords):
        raise ValueError("texture and shape sparse coordinates must match exactly")
    return flow(latent, timestep, condition, concat_cond=shape_condition)


__all__ = [
    "Stage3VisualizationComponents", "forward_texture_flow", "load_shape_encoder",
    "load_shape_decoder", "load_texture_encoder", "load_texture_flow",
    "load_visualization_components", "make_sparse_tensor",
]
