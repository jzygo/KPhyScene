"""Trainable stage-1 wrapper: partial geometry source + local DINO grid.

Only the official SS encoder/decoder are frozen.  Every parameter of the
TRELLIS.2 flow is left trainable; the confidence aggregator, per-modality
SwiGLU adapters, ray projection, and modality embeddings are trainable.  The
wrapper keeps the flow-matching equations in
``trellis.py`` so training and evaluation cannot accidentally use different
source distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import torch
from torch import nn
from torch.nn import functional as F

from .config import ExperimentConfig
from .conditioning import active_grid_coords, geometry_state_masks
from .conditioning import plucker_patch_rays
from .dino_grid import GridFeatureAggregator, GridFeatureResult
from .trellis import (
    Stage1Components,
    decode_ss,
    enable_pcos_soft_attention_bias,
    encode_ss,
    flow_matching_pair,
    forward_with_pcos_soft_attention_bias,
    load_stage1_components,
)

def _sinusoidal_embedding(
    positions: torch.Tensor,
    dim: int,
    *,
    groups: int = 3,
) -> torch.Tensor:
    half = dim // (2 * groups)
    freqs = 1.0 / (10000.0 ** (torch.arange(half, device=positions.device, dtype=torch.float32) / max(half, 1)))
    angles = positions[..., None] * freqs
    embed = torch.cat((angles.sin(), angles.cos()), dim=-1).reshape(
        *positions.shape[:-1], half * groups * 2
    )
    if half * groups * 2 < dim:
        embed = F.pad(embed, (0, dim - half * groups * 2))
    return embed


@dataclass
class FlowBatch:
    """Intermediate tensors retained for diagnostics and loss reporting."""

    full_latent: torch.Tensor
    partial_latent: torch.Tensor
    support: torch.Tensor
    known_free: torch.Tensor
    source_confidence: torch.Tensor
    source: torch.Tensor
    x_t: torch.Tensor
    target: torch.Tensor
    grid_features: torch.Tensor
    condition: torch.Tensor
    visual_condition: torch.Tensor
    combined_condition: torch.Tensor
    combined_mask: torch.Tensor
    combined_attention_bias: torch.Tensor
    spatial_condition: torch.Tensor
    visual_mask: torch.Tensor
    spatial_mask: torch.Tensor
    timestep: torch.Tensor


@dataclass
class RawFlowBatch:
    """Inputs assembled outside the module before a DDP-visible forward.

    itself: ``GridFeatureAggregator`` is trainable, and preparing it on
    ``model.module`` would bypass DDP's gradient reducer.  ``forward``
    consumes this light-weight record, constructs a :class:`FlowBatch`, and
    stores the result in ``prepared`` so the caller can compute the matching
    target loss without running the encoder/aggregator a second time.

    ``prepared`` is intentionally excluded from the constructor contract and
    is populated in-place during ``forward``.  This keeps the object friendly
    to torch DDP (which accepts arbitrary Python inputs) and to CPU test
    doubles.
    """

    full_occupancy: torch.Tensor
    partial_occupancy: torch.Tensor
    view_features: torch.Tensor
    visible: torch.Tensor
    spatial_coords: torch.Tensor | None = None
    spatial_mask: torch.Tensor | None = None
    visual_features: torch.Tensor | None = None
    visual_cameras: dict[str, torch.Tensor] | None = None
    timestep: torch.Tensor | float | None = None
    rho: float | torch.Tensor | None = None
    sigma_min: float | None = None
    noise: torch.Tensor | None = None
    known_free: torch.Tensor | None = None
    prepared: FlowBatch | None = field(default=None, repr=False)

    @property
    def grid_features(self) -> torch.Tensor:
        """Alias matching the prepared ``FlowBatch`` field terminology."""

        return self.view_features


class GatedFFN(nn.Module):
    """Layer-normalized SwiGLU adapter for one conditioning modality."""

    def __init__(self, dim: int, *, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = int(hidden_dim or dim * 4)
        self.norm = nn.LayerNorm(dim)
        self.in_projection = nn.Linear(dim, hidden * 2)
        self.out_projection = nn.Linear(hidden, dim)

    def forward(self, features: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        normalized = self.norm(features)
        gate, value = self.in_projection(normalized).chunk(2, dim=-1)
        output = self.out_projection(F.silu(gate) * value)
        if valid is not None:
            output = output * valid[..., None].to(
                dtype=output.dtype, device=output.device
            )
        return output


def _combine_conditions(
    spatial_condition: torch.Tensor,
    spatial_mask: torch.Tensor,
    visual_condition: torch.Tensor,
    visual_mask: torch.Tensor,
    visual_attention_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate per-sample modality tokens into one padded dense context.

    TRELLIS' dense SS flow expects ``[B,L,D]`` context.  Boolean selection
    flattens a batch, so here we restore sample boundaries and pad to the
    maximum combined token count.  The production runner uses one object per
    rank, so its context contains no inter-sample padding.
    """

    batch = spatial_condition.shape[0]
    if visual_condition.shape[0] != batch:
        raise ValueError(
            "spatial and visual conditions have different batch sizes: "
            f"{spatial_condition.shape[0]} != {visual_condition.shape[0]}"
        )
    spatial_counts = spatial_mask.sum(dim=1)
    visual_counts = visual_mask.sum(dim=1)
    counts = spatial_counts + visual_counts
    max_count = int(counts.max().item())
    if int(max_count) == 0:
        raise ValueError("every sample has no conditioning tokens")
    combined = spatial_condition.new_zeros((batch, max_count, spatial_condition.shape[-1]))
    combined_mask = torch.zeros(
        (batch, max_count), dtype=torch.bool, device=spatial_condition.device
    )
    if visual_attention_bias is None:
        visual_attention_bias = visual_condition.new_zeros(visual_mask.shape)
    if visual_attention_bias.shape != visual_mask.shape:
        raise ValueError(
            "visual attention bias must have shape [B,visual_token_count], got "
            f"{tuple(visual_attention_bias.shape)}"
        )
    combined_attention_bias = spatial_condition.new_zeros((batch, max_count))
    for sample_index in range(batch):
        spatial_count = int(spatial_counts[sample_index].item())
        visual_count = int(visual_counts[sample_index].item())
        total = spatial_count + visual_count
        if total == 0:
            raise ValueError(f"sample {sample_index} has no conditioning tokens")
        spatial_tokens = spatial_condition[sample_index][spatial_mask[sample_index]]
        visual_tokens = visual_condition[sample_index][visual_mask[sample_index]]
        combined[sample_index, :total] = torch.cat((spatial_tokens, visual_tokens), dim=0)
        combined_mask[sample_index, :total] = True
        combined_attention_bias[sample_index, spatial_count:total] = (
            visual_attention_bias[sample_index][visual_mask[sample_index]].to(
                dtype=combined_attention_bias.dtype
            )
        )
    # Variable-length batches require a hard pad mask.  Valid spatial tokens
    # stay neutral (zero) and valid visual tokens retain their PCOS soft bias.
    combined_attention_bias.masked_fill_(
        ~combined_mask, -torch.finfo(combined_attention_bias.dtype).max
    )
    return combined, combined_mask, combined_attention_bias


class PartialGeometryStage1(nn.Module):
    """TRELLIS.2 SS flow with the requested architectural changes."""

    def __init__(
        self,
        components: Stage1Components,
        config: ExperimentConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.components = components
        self.source_rho = float(config.model.source_partial_weight)
        self.sigma_min = float(config.model.flow_sigma_min)
        # The SS operators are deliberately kept outside the trainable module
        # tree.  They are large frozen operators; registering them would make
        # DDP broadcast them and would put their weights in every fine-tuning
        # checkpoint.  ``load_stage1_components(..., device=...)`` places them
        # on the right device before this wrapper is constructed.
        # Keep the pretrained TRELLIS.2 latent stream unchanged.  Aggregated
        # 3D evidence enters through cross-attention beside visual evidence;
        # injecting the same dense grid into the latent tokens would duplicate
        # the modality and, through projection biases, revive empty cells.
        # Keep optimizer parameters in FP32.  Autocast controls compute
        # precision; AdamW has no implicit FP32 master copy for BF16 weights.
        self.flow = components.flow.float()
        if hasattr(self.flow, "convert_to"):
            # Official TRELLIS also stores a dtype used by manual_cast during
            # evaluation outside autocast.  Keep it consistent with weights.
            self.flow.convert_to(torch.float32)
        enable_pcos_soft_attention_bias(self.flow)
        self.aggregator = GridFeatureAggregator(
            feature_dim=int(config.model.dino_feature_dim),
            aggregate_dim=int(config.model.dino_aggregate_dim),
            hidden_dim=int(config.model.dino_mlp_hidden),
            output_dim=int(config.model.condition_dim),
        )
        condition_dim = int(config.model.condition_dim)
        self.spatial_state_projection = nn.Linear(2, condition_dim, bias=False)
        nn.init.normal_(self.spatial_state_projection.weight, std=condition_dim**-0.5)
        self.visual_feature_projection = (
            nn.Identity()
            if int(config.model.dino_feature_dim) == condition_dim
            else nn.Linear(int(config.model.dino_feature_dim), condition_dim)
        )
        self.plucker_projection = nn.Linear(6, condition_dim)
        self.visual_state_projection = nn.Linear(3, condition_dim, bias=False)
        self.visual_modality_embedding = nn.Parameter(torch.empty(condition_dim))
        self.spatial_modality_embedding = nn.Parameter(torch.empty(condition_dim))
        nn.init.normal_(self.visual_modality_embedding, std=condition_dim**-0.5)
        nn.init.normal_(self.spatial_modality_embedding, std=condition_dim**-0.5)
        self.visual_gated_ffn = GatedFFN(condition_dim)
        # Zero only the last projection: the residual starts at zero without
        # killing the gradient through every layer of the new branch.
        nn.init.zeros_(self.visual_gated_ffn.out_projection.weight)
        nn.init.zeros_(self.visual_gated_ffn.out_projection.bias)
        self.spatial_gated_ffn = GatedFFN(condition_dim)
        cond_channels = int(getattr(components.flow, "cond_channels", config.model.condition_dim))
        self.condition_projection = (
            nn.Identity()
            if cond_channels == condition_dim
            else nn.Linear(condition_dim, cond_channels)
        )
        # The SS encoder/decoder are supervision and visualisation operators,
        # not trainable parts of this experiment.
        components.encoder.requires_grad_(False)
        components.decoder.requires_grad_(False)
        components.encoder.eval()
        components.decoder.eval()

    @property
    def encoder(self) -> nn.Module:
        return self.components.encoder

    @property
    def decoder(self) -> nn.Module:
        return self.components.decoder

    @property
    def resolution(self) -> int:
        return int(getattr(self.components.flow, "resolution", 16))

    def train(self, mode: bool = True):  # noqa: D401 - preserve frozen modules
        result = super().train(mode)
        self.components.encoder.eval()
        self.components.decoder.eval()
        return result

    @torch.no_grad()
    def encode(self, occupancy: torch.Tensor) -> torch.Tensor:
        return encode_ss(self.encoder, occupancy, inference=True)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, *, threshold: float | None = None) -> torch.Tensor:
        return decode_ss(self.decoder, latent, threshold=threshold, inference=True)

    @staticmethod
    def support_from_occupancy(
        partial_occupancy: torch.Tensor,
        *,
        latent_resolution: int = 16,
        voxel_resolution: int = 64,
    ) -> torch.Tensor:
        """Retain the public surface-only support helper."""

        if partial_occupancy.shape[-1] != int(voxel_resolution):
            raise ValueError("partial occupancy does not match voxel_resolution")
        return geometry_state_masks(
            partial_occupancy, None, latent_resolution=latent_resolution
        )[0]

    def spatial_condition(
        self,
        grid_features: torch.Tensor,
        active_coords: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        *,
        grid_visible: torch.Tensor | None = None,
        support: torch.Tensor | None = None,
        known_free: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Serialize DINO evidence, observed surface and known-free cells."""

        if grid_features.ndim == 2:
            grid_features = grid_features[None]
        if grid_features.ndim != 3:
            raise ValueError("grid_features must have shape [B,size^3,D]")
        batch, grid_count, _ = grid_features.shape
        size = int(round(grid_count ** (1.0 / 3.0)))
        if size**3 != grid_count:
            raise ValueError(f"grid token count {grid_count} is not a cube")
        active = torch.zeros((batch, grid_count), dtype=torch.bool, device=grid_features.device)
        if grid_visible is not None:
            visible = torch.as_tensor(grid_visible, device=active.device).bool()
            if visible.ndim == 1:
                visible = visible[None]
            if visible.shape != active.shape:
                raise ValueError("grid visibility must match grid_features")
            active |= visible
        if (active_coords is None) != (active_mask is None):
            raise ValueError("active coordinates and mask must be supplied together")
        if active_coords is not None:
            coords = torch.as_tensor(active_coords, device=active.device)
            mask = torch.as_tensor(active_mask, device=active.device).bool()
            if coords.ndim != 3 or coords.shape[0] != batch or coords.shape[-1] != 3 or mask.shape != coords.shape[:2]:
                raise ValueError("active coordinates/mask must have matching [B,N,3]/[B,N] shapes")
            for index in range(batch):
                xyz = coords[index][mask[index]].long().clamp(0, size - 1)
                linear = xyz[:, 0] * size * size + xyz[:, 1] * size + xyz[:, 2]
                active[index, linear] = True

        state_maps = []
        for value in (support, known_free):
            if value is None:
                value = grid_features.new_zeros((batch, 1, size, size, size))
            else:
                value = torch.as_tensor(value, device=active.device)
                if value.shape != (batch, 1, size, size, size):
                    raise ValueError("surface/free masks must match grid spatial dimensions and batch")
            state_maps.append(value.flatten(1))
        surface, free = state_maps
        free = free * (surface == 0)
        active |= (surface > 0) | (free > 0)
        coords, mask = active_grid_coords(active, resolution=size)
        state = torch.stack((surface, free), dim=-1).to(self.spatial_state_projection.weight.dtype)
        flat = grid_features + self.spatial_state_projection(state).to(grid_features.dtype)
        linear_index = coords[..., 0] * size * size + coords[..., 1] * size + coords[..., 2]
        selected = torch.gather(
            flat, dim=1,
            index=linear_index[..., None].expand(-1, -1, flat.shape[-1]),
        )
        position = _sinusoidal_embedding(coords.to(selected.dtype), int(self.config.model.condition_dim))
        features = self.spatial_gated_ffn(selected + position.to(selected.dtype), mask)
        features = features + self.spatial_modality_embedding.to(features.dtype)
        features = features * mask[..., None].to(features.dtype)
        return self.condition_projection(features), mask

    def visual_condition(
        self,
        visual_features: torch.Tensor | None,
        visual_cameras: dict[str, torch.Tensor] | None,
        *,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cropped-view tokens with Plücker rays in object-local space."""

        device = self.plucker_projection.weight.device
        if visual_features is None or visual_cameras is None:
            condition = torch.zeros(
                (int(batch_size), 0, int(self.config.model.condition_dim)),
                device=device,
            )
            mask = torch.zeros(
                (int(batch_size), 0), dtype=torch.bool, device=device
            )
            return self.condition_projection(condition), mask
        features = torch.as_tensor(visual_features, device=device)
        unbatched = features.ndim == 4
        if unbatched:
            features = features[None]
        if features.ndim != 5 or features.shape[-1] != int(self.config.model.dino_feature_dim):
            raise ValueError(
                "visual_features must have shape [B,V,Hp,Wp,D] or [V,Hp,Wp,D], got "
                f"{tuple(features.shape)}"
            )
        batch, views, patch_height, patch_width, _ = features.shape
        if batch != int(batch_size):
            raise ValueError(
                f"visual feature batch {batch} does not match latent batch {batch_size}"
            )
        camera_keys = ("intrinsic", "camera_from_local", "prefix_tokens", "image_states")
        missing = [key for key in camera_keys if key not in visual_cameras]
        if missing:
            raise ValueError(f"visual_cameras is missing {', '.join(missing)}")
        cameras = {
            key: torch.as_tensor(value, device=device)
            for key, value in visual_cameras.items()
        }
        if unbatched:
            for key in tuple(cameras):
                cameras[key] = cameras[key][None]
        if cameras["intrinsic"].shape != (batch, views, 3, 3):
            raise ValueError("visual intrinsics must have shape [B,V,3,3]")
        if cameras["camera_from_local"].shape != (batch, views, 4, 4):
            raise ValueError("camera_from_local must have shape [B,V,4,4]")
        visible = cameras.get(
            "visible", torch.ones((batch, views), dtype=torch.bool, device=device)
        ).bool()
        if visible.shape != (batch, views):
            raise ValueError("visual camera visibility must have shape [B,V]")
        image_size = cameras.get("image_size", int(self.config.data.image_size))
        rays = plucker_patch_rays(
            cameras["camera_from_local"],
            cameras["intrinsic"],
            (patch_height, patch_width),
            image_size=image_size,
        )
        feature_dtype = self.plucker_projection.weight.dtype
        prefix = cameras["prefix_tokens"].to(feature_dtype)
        states = cameras["image_states"]
        if prefix.ndim != 4 or prefix.shape[:2] != (batch, views) or prefix.shape[-1] != features.shape[-1]:
            raise ValueError("prefix_tokens must be [B,V,Nprefix,D]")
        if states.ndim != 4 or states.shape[:2] != (batch, views):
            raise ValueError("image_states must be [B,V,H,W]")
        if not bool(((states >= 0) & (states <= 2) & (states == states.long())).all()):
            raise ValueError("image_states must contain only 0/1/2")
        # Mixed boundary patches retain proportions of all three states.
        state_features = F.one_hot(states.long(), 3).permute(0, 1, 4, 2, 3).float()
        state_features = F.adaptive_avg_pool2d(
            state_features.flatten(0, 1), (patch_height, patch_width)
        ).permute(0, 2, 3, 1).reshape(batch, views, patch_height, patch_width, 3)
        auxiliary = (
            self.plucker_projection(rays.to(feature_dtype))
            + self.visual_state_projection(state_features.to(feature_dtype))
            + self.visual_modality_embedding.to(feature_dtype)
        )
        patch_valid = visible[:, :, None].expand(-1, -1, patch_height * patch_width)
        residual = self.visual_gated_ffn(
            auxiliary.reshape(batch, -1, auxiliary.shape[-1]), patch_valid.flatten(1)
        ).reshape(batch, views, patch_height * patch_width, -1)
        original = self.visual_feature_projection(features.to(feature_dtype)).flatten(2, 3)
        # Each view retains official [CLS, registers, patches] order. Prefix
        # tokens get neither rays, mask embeddings nor modality corrections.
        condition = torch.cat((prefix, original + residual), dim=2)
        valid = visible[:, :, None].expand(-1, -1, condition.shape[2]).flatten(1)
        condition = condition.flatten(1, 2) * valid[..., None].to(condition.dtype)
        return self.condition_projection(condition), valid

    def visual_attention_bias(
        self,
        visual_features: torch.Tensor | None,
        visual_cameras: dict[str, torch.Tensor] | None,
        *,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Only packing/padding masks attention; semantics enter the residual.

        Applying the former binary foreground bias would suppress unknown
        patches and change the official RGB path even at zero initialization.
        """
        if visual_features is None or visual_cameras is None:
            return self.plucker_projection.weight.new_zeros((batch_size, 0))
        patches = torch.as_tensor(visual_features)
        prefix = torch.as_tensor(visual_cameras["prefix_tokens"])
        views = patches.shape[-4]
        count = views * (patches.shape[-3] * patches.shape[-2] + prefix.shape[-2])
        return self.plucker_projection.weight.new_zeros((batch_size, count))

    def aggregate_grid(
        self,
        view_features: torch.Tensor,
        visible: torch.Tensor,
    ) -> GridFeatureResult:
        """Run the [f_i, μ, σ] confidence MLP."""

        return self.aggregator(view_features, visible)

    def prepare_flow_batch(
        self,
        full_occupancy: torch.Tensor,
        partial_occupancy: torch.Tensor,
        grid_features: torch.Tensor,
        visible: torch.Tensor,
        *,
        timestep: torch.Tensor | float | None = None,
        rho: float | torch.Tensor | None = None,
        sigma_min: float | None = None,
        noise: torch.Tensor | None = None,
        active_coords: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        visual_features: torch.Tensor | None = None,
        visual_cameras: dict[str, torch.Tensor] | None = None,
        known_free: torch.Tensor | None = None,
    ) -> FlowBatch:
        """Encode geometry, compose source, and sample one FM point."""

        full_latent = self.encode(full_occupancy)
        partial_latent = self.encode(partial_occupancy)
        if full_latent.shape != partial_latent.shape:
            raise ValueError("full and partial SS latents have different shapes")
        support, free, confidence = geometry_state_masks(
            partial_occupancy, known_free,
            latent_resolution=int(full_latent.shape[-1]),
        )
        support, free, confidence = (
            value.to(device=full_latent.device, dtype=full_latent.dtype)
            for value in (support, free, confidence)
        )
        result = self.aggregate_grid(grid_features, visible)
        grid = result.features
        if grid.ndim == 2:
            grid = grid[None]
        time = (
            torch.rand((full_latent.shape[0],), device=full_latent.device)
            if timestep is None
            else torch.as_tensor(timestep, device=full_latent.device, dtype=full_latent.dtype)
        )
        if time.ndim == 0:
            time = time.expand(full_latent.shape[0])
        if time.ndim == 2 and time.shape[-1] == 1:
            time = time[:, 0]
        pair = flow_matching_pair(
            full_latent,
            partial_latent,
            confidence,
            time,
            rho=self.source_rho if rho is None else rho,
            sigma_min=self.sigma_min if sigma_min is None else float(sigma_min),
            noise=noise,
        )
        spatial_condition, active_mask = self.spatial_condition(
            grid,
            active_coords,
            active_mask,
            grid_visible=result.visible,
            support=support,
            known_free=free,
        )
        visual_condition, visual_mask = self.visual_condition(
            visual_features,
            visual_cameras,
            batch_size=int(full_latent.shape[0]),
        )
        visual_attention_bias = self.visual_attention_bias(
            visual_features,
            visual_cameras,
            batch_size=int(full_latent.shape[0]),
        )
        combined_condition, combined_mask, combined_attention_bias = _combine_conditions(
            spatial_condition,
            active_mask,
            visual_condition,
            visual_mask,
            visual_attention_bias,
        )
        return FlowBatch(
            full_latent=full_latent,
            partial_latent=partial_latent,
            support=support,
            known_free=free,
            source_confidence=confidence,
            source=pair.source,
            x_t=pair.x_t,
            target=pair.target,
            grid_features=grid,
            condition=spatial_condition,
            visual_condition=visual_condition,
            combined_condition=combined_condition,
            spatial_condition=spatial_condition,
            combined_mask=combined_mask,
            combined_attention_bias=combined_attention_bias,
            visual_mask=visual_mask,
            spatial_mask=active_mask,
            timestep=pair.timestep,
        )

    def forward_flow(self, batch: FlowBatch) -> torch.Tensor:
        """Predict velocity with the fully trainable TRELLIS flow."""

        # Official TRELLIS expects timesteps in [0,1000].
        time = batch.timestep.float() * 1000.0
        return forward_with_pcos_soft_attention_bias(
            self.flow,
            batch.x_t,
            time,
            batch.combined_condition,
            batch.combined_attention_bias,
            spatial_token_counts=batch.spatial_mask.sum(dim=1),
        )

    def forward(self, batch: FlowBatch | RawFlowBatch) -> torch.Tensor:
        """DDP-visible flow forward.

        ``RawFlowBatch`` is the preferred training input because it keeps the
        trainable confidence aggregator inside the DDP-wrapped call.  A
        precomputed ``FlowBatch`` remains accepted for backwards-compatible
        callers and evaluation utilities.
        """

        if isinstance(batch, RawFlowBatch):
            prepared = self.prepare_flow_batch(
                batch.full_occupancy,
                batch.partial_occupancy,
                batch.view_features,
                batch.visible,
                timestep=batch.timestep,
                rho=batch.rho,
                sigma_min=batch.sigma_min,
                noise=batch.noise,
                active_coords=batch.spatial_coords,
                active_mask=batch.spatial_mask,
                visual_features=batch.visual_features,
                visual_cameras=batch.visual_cameras,
                known_free=batch.known_free,
            )
            # Keep the target/diagnostic tensors available to the caller while
            # returning only the velocity tensor expected by DDP and ordinary
            # ``nn.Module`` code.
            batch.prepared = prepared
            return self.forward_flow(prepared)
        if isinstance(batch, FlowBatch):
            return self.forward_flow(batch)
        raise TypeError(
            "stage-1 forward expects RawFlowBatch or FlowBatch, got "
            f"{type(batch).__name__}"
        )

    def loss(self, batch: FlowBatch | RawFlowBatch) -> torch.Tensor:
        prediction = self.forward(batch)
        target_batch = batch.prepared if isinstance(batch, RawFlowBatch) else batch
        if target_batch is None:
            raise RuntimeError("RawFlowBatch was not prepared by forward")
        if prediction.shape != target_batch.target.shape:
            raise ValueError(
                f"flow prediction {tuple(prediction.shape)} != target {tuple(target_batch.target.shape)}"
            )
        return F.mse_loss(prediction.float(), target_batch.target.float())

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only flow/adaptor weights (frozen SS VAE is not serialized)."""

        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> list[str]:
        """Load matching trainable tensors from a previous new-stage run."""

        # Old v3 adapters have different semantics despite matching shapes.
        # A warm start transfers the flow only; new-format resumes restore all.
        legacy = "visual_state_projection.weight" not in state
        current = dict(self.named_parameters())
        loaded: list[str] = []
        with torch.no_grad():
            for name, value in state.items():
                if legacy and not name.startswith("flow."):
                    continue
                parameter = current.get(name)
                if parameter is None or not parameter.requires_grad or not torch.is_tensor(value):
                    continue
                if tuple(parameter.shape) != tuple(value.shape):
                    continue
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
                loaded.append(name)
        return loaded

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        device: torch.device | str,
        load_weights: bool = True,
        load_flow_weights: bool | None = None,
    ) -> "PartialGeometryStage1":
        components = load_stage1_components(
            config.paths.trellis_root,
            flow_checkpoint=config.paths.trellis_flow,
            encoder_checkpoint=config.paths.trellis_encoder,
            decoder_checkpoint=config.paths.trellis_decoder,
            load_weights=load_weights,
            load_flow_weights=load_flow_weights,
            device=device,
            flow_kwargs={
                # The official JSON defaults to ``False``.  Full stage-1
                # fine-tuning needs activation checkpointing to keep the
                # 1.3B flow's attention activations within GPU memory.
                "use_checkpoint": bool(
                    getattr(config.model, "gradient_checkpointing", False)
                )
            },
        )
        return cls(components, config).to(device)


__all__ = ["FlowBatch", "RawFlowBatch", "PartialGeometryStage1"]
