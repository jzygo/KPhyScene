"""Trainable partial-geometry wrapper around TRELLIS.2 shape SLat flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from multi_view_trellisv2_stage1.model import (
    GatedFFN,
    _combine_conditions,
    _sinusoidal_embedding,
)

from .conditioning import (
    GridFeatureAggregator,
    active_grid_coords,
    plucker_patch_rays,
    serialize_spatial_coords,
)
from .config import ExperimentConfig
from .trellis import (
    enable_sparse_pcos_attention,
    forward_sparse_flow,
    load_stage2_flow,
    make_sparse_tensor,
)


@dataclass
class Stage2Condition:
    spatial: torch.Tensor
    spatial_mask: torch.Tensor
    visual: torch.Tensor
    visual_mask: torch.Tensor
    combined: torch.Tensor
    combined_mask: torch.Tensor
    attention_bias: torch.Tensor
    aggregated_grid: torch.Tensor


@dataclass
class Stage2FlowBatch:
    target: Any
    source: Any
    x_t: Any
    target_velocity: Any
    condition: Stage2Condition
    timestep: torch.Tensor


@dataclass
class RawStage2Batch:
    target_coords: torch.Tensor
    target_feats: torch.Tensor
    view_features: torch.Tensor
    visible: torch.Tensor
    visual_features: torch.Tensor | None = None
    visual_cameras: dict[str, torch.Tensor] | None = None
    timestep: torch.Tensor | float | None = None
    noise: torch.Tensor | None = None
    prepared: Stage2FlowBatch | None = field(default=None, repr=False)


class PartialGeometryStage2(nn.Module):
    """Full shape-flow fine-tune with the shared 3D/image conditioning path."""

    def __init__(self, flow: nn.Module, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.flow = flow
        enable_sparse_pcos_attention(self.flow)
        condition_dim = int(config.model.condition_dim)
        feature_dim = int(config.model.dino_feature_dim)
        self.aggregator = GridFeatureAggregator(
            feature_dim=feature_dim,
            aggregate_dim=int(config.model.dino_aggregate_dim),
            hidden_dim=int(config.model.dino_mlp_hidden),
            output_dim=condition_dim,
        )
        self.visual_feature_projection = (
            nn.Identity()
            if feature_dim == condition_dim
            else nn.Linear(feature_dim, condition_dim)
        )
        self.plucker_projection = nn.Linear(6, condition_dim)
        self.visual_mask_bias_projection = nn.Conv2d(2, 1, kernel_size=1)
        with torch.no_grad():
            self.visual_mask_bias_projection.weight[0, 0, 0, 0] = 0.5
            self.visual_mask_bias_projection.weight[0, 1, 0, 0] = 1.0
            self.visual_mask_bias_projection.bias.zero_()
        self.visual_modality_embedding = nn.Parameter(torch.empty(condition_dim))
        self.spatial_modality_embedding = nn.Parameter(torch.empty(condition_dim))
        nn.init.normal_(self.visual_modality_embedding, std=condition_dim**-0.5)
        nn.init.normal_(self.spatial_modality_embedding, std=condition_dim**-0.5)
        self.visual_gated_ffn = GatedFFN(condition_dim)
        self.spatial_gated_ffn = GatedFFN(condition_dim)
        cond_channels = int(getattr(flow, "cond_channels", condition_dim))
        self.condition_projection = (
            nn.Identity()
            if cond_channels == condition_dim
            else nn.Linear(condition_dim, cond_channels)
        )
        self.sigma_min = float(config.model.flow_sigma_min)
        self.p_uncond = float(config.model.p_uncond)
        self.register_buffer(
            "shape_mean",
            torch.tensor(config.model.shape_latent_mean, dtype=torch.float32)[None],
            persistent=False,
        )
        self.register_buffer(
            "shape_std",
            torch.tensor(config.model.shape_latent_std, dtype=torch.float32)[None],
            persistent=False,
        )

    @property
    def resolution(self) -> int:
        return int(getattr(self.flow, "resolution", self.config.data.flow_resolution))

    def normalize_feats(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.shape_mean.to(features)) / self.shape_std.to(features)

    def denormalize_sparse(self, latent: Any) -> Any:
        return latent.replace(
            latent.feats * self.shape_std.to(latent.feats)
            + self.shape_mean.to(latent.feats)
        )

    def spatial_condition(
        self,
        grid_features: torch.Tensor,
        grid_visible: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size = int(self.config.model.grid_size)
        expected = size**3
        if grid_features.ndim == 2:
            grid_features = grid_features[None]
        if grid_visible.ndim == 1:
            grid_visible = grid_visible[None]
        if grid_features.ndim != 3 or grid_features.shape[1] != expected:
            raise ValueError(
                f"aggregated grid must be [B,{expected},D], got {tuple(grid_features.shape)}"
            )
        coords, mask = active_grid_coords(grid_visible, resolution=size)
        coords, mask = serialize_spatial_coords(coords, mask, resolution=size)
        linear = coords[..., 0] * size * size + coords[..., 1] * size + coords[..., 2]
        selected = torch.gather(
            grid_features,
            1,
            linear[..., None].expand(-1, -1, grid_features.shape[-1]),
        )
        position = _sinusoidal_embedding(
            coords.to(selected.dtype), int(self.config.model.condition_dim)
        )
        features = self.spatial_gated_ffn(
            selected + position.to(selected.dtype), mask
        )
        features = features + self.spatial_modality_embedding.to(features.dtype)
        features = features * mask[..., None].to(features.dtype)
        return self.condition_projection(features), mask

    def visual_condition(
        self,
        visual_features: torch.Tensor | None,
        visual_cameras: dict[str, torch.Tensor] | None,
        *,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.plucker_projection.weight.device
        if visual_features is None or visual_cameras is None:
            empty = torch.zeros(
                (batch_size, 0, int(self.config.model.condition_dim)), device=device
            )
            mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=device)
            return self.condition_projection(empty), mask
        features = torch.as_tensor(visual_features, device=device)
        unbatched = features.ndim == 4
        if unbatched:
            features = features[None]
        if features.ndim != 5:
            raise ValueError("visual_features must be [B,V,Hp,Wp,D] or [V,Hp,Wp,D]")
        batch, views, patch_h, patch_w, feature_dim = features.shape
        if batch != batch_size or feature_dim != int(self.config.model.dino_feature_dim):
            raise ValueError("visual feature batch/channel contract mismatch")
        cameras = {
            key: torch.as_tensor(value, device=device)
            for key, value in visual_cameras.items()
        }
        if unbatched:
            cameras = {key: value[None] for key, value in cameras.items()}
        if cameras["intrinsic"].shape != (batch, views, 3, 3):
            raise ValueError("visual intrinsics must be [B,V,3,3]")
        if cameras["camera_from_first"].shape != (batch, views, 4, 4):
            raise ValueError("visual camera_from_first must be [B,V,4,4]")
        visible = cameras.get(
            "visible", torch.ones((batch, views), dtype=torch.bool, device=device)
        ).bool()
        rays = plucker_patch_rays(
            cameras["camera_from_first"],
            cameras["intrinsic"],
            (patch_h, patch_w),
            image_size=cameras.get("image_size", int(self.config.data.image_size)),
        )
        dtype = self.plucker_projection.weight.dtype
        conditioned = self.visual_feature_projection(features.to(dtype))
        conditioned = conditioned + self.plucker_projection(rays.to(dtype))
        token_mask = visible[:, :, None, None].expand(
            -1, -1, patch_h, patch_w
        ).reshape(batch, -1)
        conditioned = conditioned.reshape(batch, -1, conditioned.shape[-1])
        conditioned = self.visual_gated_ffn(conditioned, token_mask)
        conditioned = conditioned + self.visual_modality_embedding.to(conditioned.dtype)
        conditioned = conditioned * token_mask[..., None].to(conditioned.dtype)
        return self.condition_projection(conditioned), token_mask

    def visual_attention_bias(
        self,
        visual_features: torch.Tensor | None,
        visual_cameras: dict[str, torch.Tensor] | None,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        device = self.visual_mask_bias_projection.weight.device
        if visual_features is None or visual_cameras is None:
            return torch.zeros((batch_size, 0), device=device)
        features = torch.as_tensor(visual_features, device=device)
        unbatched = features.ndim == 4
        if unbatched:
            features = features[None]
        batch, views, patch_h, patch_w, _ = features.shape
        if "mask" not in visual_cameras:
            return features.new_zeros((batch, views * patch_h * patch_w))
        mask = torch.as_tensor(visual_cameras["mask"], device=device)
        if unbatched:
            mask = mask[None]
        if mask.ndim != 4 or tuple(mask.shape[:2]) != (batch, views):
            raise ValueError("visual masks must be [B,V,H,W]")
        logits = mask.float().mul(2).sub(1).reshape(
            batch * views, 1, mask.shape[-2], mask.shape[-1]
        )
        pooled = torch.cat(
            [
                F.adaptive_avg_pool2d(logits, (patch_h, patch_w)),
                F.adaptive_max_pool2d(logits, (patch_h, patch_w)),
            ],
            dim=1,
        ).to(self.visual_mask_bias_projection.weight.dtype)
        bias = F.logsigmoid(self.visual_mask_bias_projection(pooled))
        return bias.reshape(batch, views * patch_h * patch_w)

    def prepare_condition(
        self,
        view_features: torch.Tensor,
        visible: torch.Tensor,
        visual_features: torch.Tensor | None,
        visual_cameras: dict[str, torch.Tensor] | None,
        *,
        batch_size: int = 1,
        apply_dropout: bool = False,
    ) -> Stage2Condition:
        aggregate = self.aggregator(view_features, visible)
        grid = aggregate.features
        if grid.ndim == 2:
            grid = grid[None]
        grid_visible = aggregate.visible
        if grid_visible.ndim == 1:
            grid_visible = grid_visible[None]
        spatial, spatial_mask = self.spatial_condition(grid, grid_visible)
        visual, visual_mask = self.visual_condition(
            visual_features, visual_cameras, batch_size=batch_size
        )
        visual_bias = self.visual_attention_bias(
            visual_features, visual_cameras, batch_size=batch_size
        )
        combined, combined_mask, attention_bias = _combine_conditions(
            spatial, spatial_mask, visual, visual_mask, visual_bias
        )
        if apply_dropout and self.p_uncond > 0:
            drop = torch.rand((batch_size,), device=combined.device) < self.p_uncond
            combined = torch.where(drop[:, None, None], torch.zeros_like(combined), combined)
            neutral = torch.zeros_like(attention_bias)
            neutral.masked_fill_(
                ~combined_mask, -torch.finfo(neutral.dtype).max
            )
            attention_bias = torch.where(drop[:, None], neutral, attention_bias)
        return Stage2Condition(
            spatial=spatial,
            spatial_mask=spatial_mask,
            visual=visual,
            visual_mask=visual_mask,
            combined=combined,
            combined_mask=combined_mask,
            attention_bias=attention_bias,
            aggregated_grid=grid,
        )

    def prepare_flow_batch(self, raw: RawStage2Batch) -> Stage2FlowBatch:
        device = self.shape_mean.device
        raw_feats = torch.as_tensor(raw.target_feats, device=device, dtype=torch.float32)
        coords = torch.as_tensor(raw.target_coords, device=device, dtype=torch.int32)
        if raw_feats.ndim != 2 or raw_feats.shape[1] != 32:
            raise ValueError("shape target feats must be [N,32]")
        target = make_sparse_tensor(
            self.config, coords, self.normalize_feats(raw_feats), batch_size=1
        )
        noise_feats = (
            torch.randn_like(target.feats)
            if raw.noise is None
            else torch.as_tensor(raw.noise, device=device, dtype=target.dtype)
        )
        if noise_feats.shape != target.feats.shape:
            raise ValueError("stage2 noise must match target feature shape")
        source = target.replace(noise_feats)
        time = (
            torch.rand((target.shape[0],), device=device)
            if raw.timestep is None
            else torch.as_tensor(raw.timestep, device=device, dtype=torch.float32)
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
            raw.view_features,
            raw.visible,
            raw.visual_features,
            raw.visual_cameras,
            batch_size=int(target.shape[0]),
            apply_dropout=self.training,
        )
        return Stage2FlowBatch(
            target=target,
            source=source,
            x_t=x_t,
            target_velocity=velocity,
            condition=condition,
            timestep=time,
        )

    def forward_denoise(
        self,
        latent: Any,
        timestep_1000: torch.Tensor,
        condition: Stage2Condition,
        *,
        unconditional: bool = False,
    ) -> Any:
        context = condition.combined
        bias = condition.attention_bias
        if unconditional:
            context = torch.zeros_like(context)
            bias = torch.zeros_like(bias)
            bias.masked_fill_(
                ~condition.combined_mask, -torch.finfo(bias.dtype).max
            )
        return forward_sparse_flow(
            self.flow, latent, timestep_1000.float(), context, bias
        )

    def forward(self, batch: RawStage2Batch | Stage2FlowBatch) -> torch.Tensor:
        prepared = self.prepare_flow_batch(batch) if isinstance(batch, RawStage2Batch) else batch
        if isinstance(batch, RawStage2Batch):
            batch.prepared = prepared
        prediction = self.forward_denoise(
            prepared.x_t, prepared.timestep * 1000.0, prepared.condition
        )
        return prediction.feats

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> list[str]:
        current = dict(self.named_parameters())
        loaded: list[str] = []
        with torch.no_grad():
            for name, value in state.items():
                parameter = current.get(name)
                if parameter is None or tuple(parameter.shape) != tuple(value.shape):
                    continue
                parameter.copy_(value.to(parameter))
                loaded.append(name)
        return loaded

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        device: torch.device | str,
        load_weights: bool = True,
    ) -> "PartialGeometryStage2":
        flow = load_stage2_flow(config, device=device, load_weights=load_weights)
        return cls(flow, config).to(device)


__all__ = [
    "PartialGeometryStage2", "RawStage2Batch", "Stage2Condition",
    "Stage2FlowBatch",
]
