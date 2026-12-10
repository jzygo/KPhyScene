"""Official shape-conditioned texture flow with a residual image adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from multi_view_trellisv2_stage1.conditioning import plucker_patch_rays
from multi_view_trellisv2_stage1.model import GatedFFN
from multi_view_trellisv2_stage2.trellis import make_sparse_tensor

from .config import ExperimentConfig
from .trellis import forward_texture_flow, load_texture_flow


@dataclass
class Stage3Condition:
    # Official sparse attention accepts one variable-length context per item.
    tokens: list[torch.Tensor]


@dataclass
class Stage3FlowBatch:
    target: Any
    source: Any
    x_t: Any
    target_velocity: Any
    shape_condition: Any
    condition: Stage3Condition
    timestep: torch.Tensor


@dataclass
class RawStage3Batch:
    target_coords: torch.Tensor
    shape_feats: torch.Tensor
    texture_feats: torch.Tensor
    visual_features: torch.Tensor
    visual_cameras: dict[str, torch.Tensor]
    timestep: torch.Tensor | float | None = None
    noise: torch.Tensor | None = None
    prepared: Stage3FlowBatch | None = field(default=None, repr=False)


class PartialGeometryStage3(nn.Module):
    """Shape concatenation + image cross-attention; no spatial-token branch."""

    def __init__(self, flow: torch.nn.Module, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.flow = flow.float()
        if hasattr(flow, "convert_to"):
            flow.convert_to(torch.float32)
        if int(getattr(flow, "in_channels", 64)) != 64 or int(getattr(flow, "out_channels", 32)) != 32:
            raise ValueError("stage3 texture flow must have 64 input and 32 output channels")
        dim = int(config.model.condition_dim)
        if int(config.model.dino_feature_dim) != dim or int(getattr(flow, "cond_channels", dim)) != dim:
            raise ValueError("DINO, adapter and official flow condition dimensions must match")
        self.plucker_projection = nn.Linear(6, dim)
        self.visual_modality_embedding = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.visual_modality_embedding, std=dim**-0.5)
        self.visual_gated_ffn = GatedFFN(dim)
        nn.init.zeros_(self.visual_gated_ffn.out_projection.weight)
        nn.init.zeros_(self.visual_gated_ffn.out_projection.bias)
        self.sigma_min = float(config.model.flow_sigma_min)
        self.p_uncond = float(config.model.p_uncond)
        self.register_buffer("shape_mean", torch.tensor(config.model.shape_latent_mean)[None], persistent=False)
        self.register_buffer("shape_std", torch.tensor(config.model.shape_latent_std)[None], persistent=False)
        self.register_buffer(
            "texture_mean",
            torch.tensor(config.model.texture_latent_mean, dtype=torch.float32)[None],
            persistent=False,
        )
        self.register_buffer(
            "texture_std",
            torch.tensor(config.model.texture_latent_std, dtype=torch.float32)[None],
            persistent=False,
        )

    def normalize_feats(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.shape_mean.to(features)) / self.shape_std.to(features)

    def prepare_condition(
        self,
        visual_features: torch.Tensor,
        visual_cameras: dict[str, torch.Tensor],
        *,
        batch_size: int = 1,
        apply_dropout: bool = False,
    ) -> Stage3Condition:
        device = self.plucker_projection.weight.device
        features = torch.as_tensor(visual_features, device=device)
        required = ("intrinsic", "camera_from_local", "prefix_tokens")
        missing = [key for key in required if key not in visual_cameras]
        if missing:
            raise ValueError(f"visual_cameras is missing {', '.join(missing)}")
        cameras = {key: torch.as_tensor(value, device=device) for key, value in visual_cameras.items()}
        if features.ndim == 4:
            features = features[None]
            cameras = {key: value[None] for key, value in cameras.items()}
        if features.ndim != 5 or features.shape[-1] != int(self.config.model.condition_dim):
            raise ValueError("visual_features must be [B,V,Hp,Wp,D] or [V,Hp,Wp,D]")
        batch, views, height, width, dim = features.shape
        if batch != batch_size:
            raise ValueError("visual feature batch must match latent batch")
        prefix = cameras["prefix_tokens"]
        if prefix.ndim != 4 or prefix.shape[:2] != (batch, views) or prefix.shape[-1] != dim:
            raise ValueError("prefix_tokens must be [B,V,Nprefix,D]")
        visible = cameras.get("visible", torch.ones((batch, views), device=device, dtype=torch.bool)).bool()
        if visible.shape != (batch, views) or not bool(visible.any(dim=1).all()):
            raise ValueError("each sample must have at least one visible image view")
        rays = plucker_patch_rays(
            cameras["camera_from_local"], cameras["intrinsic"], (height, width),
            image_size=cameras.get("image_size", int(self.config.data.image_size)),
        )
        dtype = self.plucker_projection.weight.dtype
        auxiliary = self.plucker_projection(rays.to(dtype)) + self.visual_modality_embedding.to(dtype)
        residual = self.visual_gated_ffn(auxiliary).reshape(batch, views, height * width, dim)
        patches = features.to(dtype).flatten(2, 3) + residual
        # Preserve official [CLS, registers, patches] order within each view.
        # Only patches receive the zero-initialized ray/modality residual.
        tokens = torch.cat((prefix.to(patches.dtype), patches), dim=2)
        context = [tokens[i, visible[i]].flatten(0, 1) for i in range(batch)]
        if apply_dropout and self.p_uncond > 0:
            drop = torch.rand(batch, device=device) < self.p_uncond
            context = [torch.where(drop[i], torch.zeros_like(value), value) for i, value in enumerate(context)]
        return Stage3Condition(context)

    def normalize_texture(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.texture_mean.to(features)) / self.texture_std.to(features)

    def denormalize_texture_sparse(self, latent: Any) -> Any:
        return latent.replace(
            latent.feats * self.texture_std.to(latent.feats)
            + self.texture_mean.to(latent.feats)
        )

    def prepare_flow_batch(self, raw: RawStage3Batch) -> Stage3FlowBatch:
        device = self.shape_mean.device
        coords = torch.as_tensor(raw.target_coords, device=device, dtype=torch.int32)
        shape_feats = torch.as_tensor(raw.shape_feats, device=device, dtype=torch.float32)
        texture_feats = torch.as_tensor(raw.texture_feats, device=device, dtype=torch.float32)
        if shape_feats.ndim != 2 or shape_feats.shape[1] != 32:
            raise ValueError("shape condition must be [N,32]")
        if texture_feats.shape != shape_feats.shape:
            raise ValueError("texture target must match shape condition [N,32]")
        shape = make_sparse_tensor(
            self.config, coords, self.normalize_feats(shape_feats), batch_size=1
        )
        target = make_sparse_tensor(
            self.config, coords, self.normalize_texture(texture_feats), batch_size=1
        )
        noise_feats = torch.randn_like(target.feats) if raw.noise is None else torch.as_tensor(
            raw.noise, device=device, dtype=target.dtype
        )
        if noise_feats.shape != target.feats.shape:
            raise ValueError("stage3 noise must match the texture target")
        source = target.replace(noise_feats)
        time = torch.rand((target.shape[0],), device=device) if raw.timestep is None else torch.as_tensor(
            raw.timestep, device=device, dtype=torch.float32
        )
        if time.ndim == 0:
            time = time.expand(target.shape[0])
        if time.shape != (target.shape[0],):
            raise ValueError("timestep must contain one value per sparse batch item")
        token_time = time[target.coords[:, 0].long(), None].to(target.feats.dtype)
        x_t = target.replace(
            (1 - token_time) * target.feats
            + (self.sigma_min + (1 - self.sigma_min) * token_time) * source.feats
        )
        velocity = target.replace((1 - self.sigma_min) * source.feats - target.feats)
        condition = self.prepare_condition(
            raw.visual_features,
            raw.visual_cameras,
            batch_size=int(target.shape[0]),
            apply_dropout=self.training,
        )
        return Stage3FlowBatch(
            target=target,
            source=source,
            x_t=x_t,
            target_velocity=velocity,
            shape_condition=shape,
            condition=condition,
            timestep=time,
        )

    def forward_denoise(
        self,
        latent: Any,
        timestep_1000: torch.Tensor,
        condition: Stage3Condition,
        shape_condition: Any,
        *,
        unconditional: bool = False,
    ) -> Any:
        context = condition.tokens
        if unconditional:
            context = [torch.zeros_like(value) for value in context]
        # Evaluation also needs mixed precision for official FlashAttention;
        # keep optimizer parameters in FP32, as in multi_view_trellisv2_stage1.
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.config.train.precision)
        device_type = self.shape_mean.device.type
        with torch.autocast(device_type, dtype=dtype, enabled=device_type == "cuda" and dtype is not None):
            return forward_texture_flow(
                self.flow, latent, timestep_1000.float(), context, shape_condition,
            )

    def forward(self, batch: RawStage3Batch | Stage3FlowBatch) -> torch.Tensor:
        prepared = self.prepare_flow_batch(batch) if isinstance(batch, RawStage3Batch) else batch
        if isinstance(batch, RawStage3Batch):
            batch.prepared = prepared
        prediction = self.forward_denoise(
            prepared.x_t,
            prepared.timestep * 1000.0,
            prepared.condition,
            prepared.shape_condition,
        )
        return prediction.feats

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.named_parameters() if value.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> list[str]:
        parameters = dict(self.named_parameters())
        if parameters.keys() != state.keys() or any(parameters[name].shape != value.shape for name, value in state.items()):
            raise ValueError("stage3 checkpoint architecture mismatch; use a checkpoint with the image-only residual adapter")
        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(value.to(parameters[name]))
        return list(state)

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        device: torch.device | str,
        load_weights: bool = True,
    ) -> "PartialGeometryStage3":
        flow = load_texture_flow(config, device=device, load_weights=load_weights)
        return cls(flow, config).to(device)


__all__ = ["PartialGeometryStage3", "RawStage3Batch", "Stage3Condition", "Stage3FlowBatch"]
