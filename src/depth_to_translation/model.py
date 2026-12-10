"""VGGT-style object transformer with VecSetX/DINOv3 anchor fusion."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class _AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, *, geometry_start: int = 3, geometry_count: int = 1024, register_count: int = 64, internal_object_chunk_size: int = 1):
        super().__init__()
        self.geometry_start = int(geometry_start)
        self.geometry_count = int(geometry_count)
        self.register_count = int(register_count)
        self.internal_object_chunk_size = max(1, int(internal_object_chunk_size))
        self.internal_norm = nn.LayerNorm(dim)
        self.internal_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.internal_ffn_norm = nn.LayerNorm(dim)
        self.internal_ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.inter_norm = nn.LayerNorm(dim)
        self.inter_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.inter_ffn_norm = nn.LayerNorm(dim)
        self.inter_ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor, visual_delta: torch.Tensor | None = None) -> torch.Tensor:
        batch, objects, tokens, dim = x.shape
        # Object streams are independent during this stage. Process them in
        # small chunks so 1091-token sequences do not multiply their FFN
        # activation by the number of visible objects in the scene.
        internal_parts = []
        for start in range(0, objects, self.internal_object_chunk_size):
            stop = min(start + self.internal_object_chunk_size, objects)
            object_tokens = x[:, start:stop]
            if visual_delta is not None:
                geometry_stop = self.geometry_start + self.geometry_count
                object_tokens = torch.cat(
                    (
                        object_tokens[:, :, :self.geometry_start],
                        object_tokens[:, :, self.geometry_start:geometry_stop]
                        + visual_delta[:, start:stop],
                        object_tokens[:, :, geometry_stop:],
                    ),
                    dim=2,
                )
            internal = object_tokens.reshape(batch * (stop - start), tokens, dim)
            residual = internal
            internal = self.internal_norm(internal)
            internal = residual + self.internal_attn(internal, internal, internal, need_weights=False)[0]
            internal = internal + self.internal_ffn(self.internal_ffn_norm(internal))
            internal_parts.append(internal.reshape(batch, stop - start, tokens, dim))
        x = torch.cat(internal_parts, dim=1)
        # Only the position token and registers participate in object exchange.
        register_start = tokens - self.register_count
        shared_indices = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=x.device),
                torch.arange(register_start, tokens, device=x.device),
            )
        )
        shared_count = 1 + self.register_count
        shared = x.index_select(2, shared_indices).reshape(
            batch, objects * shared_count, dim
        )
        residual = shared
        shared = self.inter_norm(shared)
        shared = residual + self.inter_attn(shared, shared, shared, need_weights=False)[0]
        shared = shared + self.inter_ffn(self.inter_ffn_norm(shared))
        shared = shared.reshape(batch, objects, shared_count, dim)
        x = x.clone()
        x[:, :, shared_indices] = shared
        return x


class ObjectTranslationTransformer(nn.Module):
    """Predict object-local centres from VecSetX geometry and DINOv3 evidence."""

    def __init__(
        self,
        *,
        token_dim: int = 32,
        model_dim: int = 768,
        heads: int = 12,
        layers: int = 12,
        object_tokens: int = 1091,
        geometry_tokens: int = 1024,
        register_tokens: int = 64,
        visual_feature_dim: int = 1024,
        dropout: float = 0.0,
        gradient_checkpointing: bool = True,
        internal_object_chunk_size: int = 4,
    ):
        super().__init__()
        expected = 3 + int(geometry_tokens) + int(register_tokens)
        if object_tokens != expected:
            raise ValueError(f"object_tokens must be {expected}")
        if model_dim <= 0 or heads <= 0 or layers <= 0 or model_dim % heads != 0:
            raise ValueError("model_dim must be positive and divisible by heads")
        self.token_dim = int(token_dim)
        self.model_dim = int(model_dim)
        self.object_tokens = int(object_tokens)
        self.geometry_tokens = int(geometry_tokens)
        self.register_count = int(register_tokens)
        self.visual_feature_dim = int(visual_feature_dim)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.internal_object_chunk_size = max(1, int(internal_object_chunk_size))
        self.input_projection = nn.Linear(self.token_dim, self.model_dim)
        self.anchor_geometry_projection = nn.Linear(32, self.model_dim)
        stat_dim = self.visual_feature_dim * 3
        self.visual_feature_mlp = nn.Sequential(nn.Linear(stat_dim, self.model_dim), nn.GELU(), nn.Linear(self.model_dim, self.model_dim))
        self.visual_weight_mlp = nn.Sequential(nn.Linear(stat_dim, self.model_dim // 2), nn.GELU(), nn.Linear(self.model_dim // 2, 1))
        self.visual_projection = nn.Linear(self.model_dim, self.model_dim)
        self.visual_mean_projection = nn.Linear(self.visual_feature_dim, self.model_dim)
        self.visual_gate = nn.Parameter(torch.tensor(-2.0))
        self.learnable_position_token = nn.Parameter(torch.zeros(1, 1, self.model_dim))
        self.observation_projection = nn.Linear(4, self.model_dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, 1, self.register_count, self.model_dim))
        self.layers = nn.ModuleList(
            [
                _AttentionBlock(
                    self.model_dim,
                    heads,
                    dropout,
                    geometry_count=self.geometry_tokens,
                    register_count=self.register_count,
                    internal_object_chunk_size=self.internal_object_chunk_size,
                )
                for _ in range(layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.model_dim)
        self.translation_head = nn.Sequential(nn.Linear(self.model_dim, self.model_dim // 2), nn.GELU(), nn.Linear(self.model_dim // 2, 3))
        nn.init.normal_(self.learnable_position_token, std=0.02)
        nn.init.normal_(self.register_tokens, std=0.02)

    @classmethod
    def from_config(cls, config: Any) -> "ObjectTranslationTransformer":
        return cls(
            token_dim=int(config.token_dim), model_dim=int(config.model_dim), heads=int(config.model_heads), layers=int(config.model_layers),
            object_tokens=int(config.object_tokens), geometry_tokens=int(getattr(config, "geometry_tokens", 64)),
            register_tokens=int(getattr(config, "register_tokens", 64)), visual_feature_dim=int(getattr(config, "visual_feature_dim", 1024)),
            dropout=float(config.dropout),
            gradient_checkpointing=bool(getattr(config, "gradient_checkpointing", True)),
            internal_object_chunk_size=int(getattr(config, "internal_object_chunk_size", 4)),
        )

    @staticmethod
    def _projection_input_dtype(module: nn.Module, tensor: torch.Tensor) -> torch.dtype:
        """Choose an input dtype without defeating CUDA autocast.

        Frozen visual features are stored compactly on the host and may arrive
        as FP16.  Under BF16 autocast, eagerly converting them to FP32 creates
        a second, very large working tensor before every MLP.  Let autocast's
        reduced dtype flow into the linear layers instead; only the FP32 path
        promotes inputs to the trainable module's parameter dtype.
        """
        if torch.is_autocast_enabled(device_type=tensor.device.type):
            return torch.get_autocast_dtype(tensor.device.type)
        return next(module.parameters()).dtype

    def _visual_delta(
        self,
        anchor_geometry: torch.Tensor | None,
        anchor_visual_mean: torch.Tensor | None,
        anchor_visual_variance: torch.Tensor | None,
        anchor_visual_views: torch.Tensor | None = None,
        anchor_visible: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if anchor_geometry is None:
            return None
        if anchor_geometry.ndim != 4 or anchor_geometry.shape[-1] != 32:
            raise ValueError("anchor_geometry must have shape [B,N,1024,32]")

        has_views = (
            anchor_visual_views is not None
            and anchor_visible is not None
            and anchor_visual_views.ndim == 5
            and anchor_visual_views.shape[3] > 0
        )
        if has_views:
            if (
                anchor_visual_views.shape[:3] != anchor_geometry.shape[:3]
                or anchor_visual_views.shape[-1] != self.visual_feature_dim
                or anchor_visible.shape != anchor_visual_views.shape[:4]
            ):
                raise ValueError("anchor_visual_views/anchor_visible have incompatible shapes")
        else:
            # Mean/variance are optional when per-view features are supplied:
            # the statistics are recomputed from those views below.  This
            # avoids transferring a redundant [N,1024,1024] pair to CUDA.
            if anchor_visual_mean is None:
                return None
            if (
                anchor_visual_mean.shape[:3] != anchor_geometry.shape[:3]
                or anchor_visual_mean.shape[-1] != self.visual_feature_dim
            ):
                raise ValueError("anchor_visual_mean must have shape [B,N,1024,visual_feature_dim]")
            if anchor_visual_variance is None:
                anchor_visual_variance = torch.zeros_like(anchor_visual_mean)
            if anchor_visual_variance.shape != anchor_visual_mean.shape:
                raise ValueError("anchor_visual_variance must match anchor_visual_mean")

        geometry_dtype = self._projection_input_dtype(self.anchor_geometry_projection, anchor_geometry)
        geometry = self.anchor_geometry_projection(anchor_geometry.to(dtype=geometry_dtype))
        batch, objects, anchors, dim = geometry.shape
        if anchors % self.geometry_tokens != 0:
            raise ValueError("1024 VecSetX anchors must divide evenly into geometry_tokens")
        group = anchors // self.geometry_tokens
        object_chunk = max(1, self.internal_object_chunk_size)
        anchor_chunk = 32

        if has_views:
            # Process both object and anchor dimensions in chunks.  The old
            # implementation only chunked anchors, so a scene with 100
            # objects still materialized [100,32,16,3072] statistics.  The
            # result retains the complete [N,1024,model_dim] residual, but the
            # 3072-wide MLP working set is bounded by the chunk sizes.
            visual_object_parts: list[torch.Tensor] = []
            for object_start in range(0, objects, object_chunk):
                object_stop = min(object_start + object_chunk, objects)
                visual_anchor_parts: list[torch.Tensor] = []
                for anchor_start in range(0, anchors, anchor_chunk):
                    anchor_stop = min(anchor_start + anchor_chunk, anchors)
                    views = anchor_visual_views[:, object_start:object_stop, anchor_start:anchor_stop]
                    visible_mask = anchor_visible[:, object_start:object_stop, anchor_start:anchor_stop]
                    feature_dtype = self._projection_input_dtype(self.visual_feature_mlp, views)
                    views = views.to(dtype=feature_dtype)
                    visible = visible_mask.to(dtype=feature_dtype)
                    count = visible.sum(dim=3, keepdim=True).clamp_min(1.0)
                    mean = (views * visible[..., None]).sum(dim=3) / count
                    variance = (
                        (views - mean[:, :, :, None]).square() * visible[..., None]
                    ).sum(dim=3) / count
                    stats = torch.cat(
                        (
                            views,
                            mean[:, :, :, None].expand(
                                -1, -1, -1, views.shape[3], -1
                            ),
                            variance[:, :, :, None].expand(
                                -1, -1, -1, views.shape[3], -1
                            ),
                        ),
                        dim=-1,
                    )
                    transformed = self.visual_projection(self.visual_feature_mlp(stats))
                    logits = self.visual_weight_mlp(stats).squeeze(-1).masked_fill(
                        ~visible_mask, -torch.inf
                    )
                    alpha = torch.softmax(logits, dim=3)
                    alpha = torch.where(visible_mask, alpha, torch.zeros_like(alpha))
                    weighted = (transformed * alpha[..., None]).sum(dim=3)
                    mean_projected = self.visual_mean_projection(mean)
                    visual_anchor = mean_projected + weighted
                    no_view = visible_mask.sum(dim=3) == 0
                    visual_anchor = torch.where(
                        no_view[..., None], mean_projected, visual_anchor
                    )
                    visual_anchor_parts.append(visual_anchor)
                visual_object_parts.append(torch.cat(visual_anchor_parts, dim=2))
            visual_anchor = torch.cat(visual_object_parts, dim=1)
        else:
            # With no per-view tensor the weight MLP's softmax has size one,
            # hence alpha is identically one.  Skip that no-op branch and
            # chunk the summary-only path as well; otherwise [N,1024,3072]
            # FP32 stats dominate memory when view storage is disabled.
            visual_object_parts = []
            for object_start in range(0, objects, object_chunk):
                object_stop = min(object_start + object_chunk, objects)
                visual_anchor_parts = []
                for anchor_start in range(0, anchors, anchor_chunk):
                    anchor_stop = min(anchor_start + anchor_chunk, anchors)
                    mean = anchor_visual_mean[:, object_start:object_stop, anchor_start:anchor_stop]
                    variance = anchor_visual_variance[:, object_start:object_stop, anchor_start:anchor_stop]
                    feature_dtype = self._projection_input_dtype(self.visual_feature_mlp, mean)
                    mean = mean.to(dtype=feature_dtype)
                    variance = variance.to(dtype=feature_dtype)
                    stats = torch.cat((mean, mean, variance), dim=-1)
                    transformed = self.visual_projection(self.visual_feature_mlp(stats))
                    visual_anchor_parts.append(
                        self.visual_mean_projection(mean) + transformed
                    )
                visual_object_parts.append(torch.cat(visual_anchor_parts, dim=2))
            visual_anchor = torch.cat(visual_object_parts, dim=1)

        visual = visual_anchor.reshape(batch, objects, self.geometry_tokens, group, dim).mean(dim=3)
        # The anchor sequence itself participates in the fusion residual as a
        # stable geometric carrier; the packed input token remains its primary
        # path, while this branch keeps the 1024-anchor/visual correspondence
        # explicit before every local self-attention.
        visual = visual + 0.1 * geometry.reshape(batch, objects, self.geometry_tokens, group, dim).mean(dim=3)
        return torch.sigmoid(self.visual_gate).to(visual.dtype) * visual

    def forward(self, tokens: torch.Tensor, observation_metadata: torch.Tensor | None = None, anchor_geometry: torch.Tensor | None = None, anchor_visual_mean: torch.Tensor | None = None, anchor_visual_variance: torch.Tensor | None = None, anchor_visual_views: torch.Tensor | None = None, anchor_visible: torch.Tensor | None = None) -> torch.Tensor:
        squeeze = tokens.ndim == 3
        if squeeze:
            tokens = tokens[None]
            # ``DepthTranslationDataset`` yields one scene at a time. Keep
            # every optional anchor tensor aligned with the synthetic batch
            # dimension added above; otherwise the packed token path and the
            # full 1024-anchor path disagree on rank.
            if anchor_geometry is not None and anchor_geometry.ndim == 3:
                anchor_geometry = anchor_geometry[None]
            if anchor_visual_mean is not None and anchor_visual_mean.ndim == 3:
                anchor_visual_mean = anchor_visual_mean[None]
            if anchor_visual_variance is not None and anchor_visual_variance.ndim == 3:
                anchor_visual_variance = anchor_visual_variance[None]
            if anchor_visual_views is not None and anchor_visual_views.ndim == 4:
                anchor_visual_views = anchor_visual_views[None]
            if anchor_visible is not None and anchor_visible.ndim == 3:
                anchor_visible = anchor_visible[None]
        if tokens.ndim != 4 or tokens.shape[2] != self.object_tokens or tokens.shape[-1] != self.token_dim:
            raise ValueError(f"tokens must have shape [B,N,{self.object_tokens},{self.token_dim}]")
        batch, objects = tokens.shape[:2]
        x = self.input_projection(tokens)
        x[:, :, 0] = self.learnable_position_token
        x[:, :, -self.register_count:] = self.register_tokens
        if observation_metadata is not None:
            if observation_metadata.ndim == 2:
                observation_metadata = observation_metadata[None]
            if observation_metadata.shape[:2] != (batch, objects) or observation_metadata.shape[-1] != 4:
                raise ValueError("observation_metadata must have shape [B,N,4]")
            x[:, :, 1] = x[:, :, 1] + self.observation_projection(observation_metadata.to(x.dtype))
        # The per-view visual branch materializes a wide [object, anchor, view]
        # working set (1024-D DINO features expanded to model width).  When it
        # is evaluated normally, autograd keeps the MLP inputs for every
        # anchor chunk until the transformer backward pass, which can consume
        # many GiB even though the resulting delta is comparatively small.
        # Checkpoint this branch separately so those intermediates are
        # discarded after the forward and recomputed only when gradients are
        # needed.  This preserves gradients for the visual fusion parameters
        # while keeping the existing per-view feature contract unchanged.
        has_per_view_inputs = (
            anchor_visual_views is not None
            and anchor_visible is not None
            and anchor_visual_views.ndim == 5
            and anchor_visual_views.shape[3] > 0
        )
        if (
            self.training
            and self.gradient_checkpointing
            and anchor_geometry is not None
            and (anchor_visual_mean is not None or has_per_view_inputs)
        ):
            if has_per_view_inputs:
                # Per-view statistics are derived inside the checkpointed
                # function.  Do not retain or transfer a duplicate mean/var
                # tensor just to satisfy the old API shape check.
                delta = checkpoint(
                    lambda geometry, views, visible: self._visual_delta(
                        geometry, None, None, views, visible
                    ),
                    anchor_geometry,
                    anchor_visual_views,
                    anchor_visible,
                    use_reentrant=False,
                )
            else:
                delta = checkpoint(
                    lambda geometry, mean, variance: self._visual_delta(geometry, mean, variance),
                    anchor_geometry,
                    anchor_visual_mean,
                    anchor_visual_variance if anchor_visual_variance is not None else torch.zeros_like(anchor_visual_mean),
                    use_reentrant=False,
                )
        else:
            delta = self._visual_delta(anchor_geometry, anchor_visual_mean, anchor_visual_variance, anchor_visual_views, anchor_visible)
        for layer in self.layers:
            if self.training and self.gradient_checkpointing:
                # Non-reentrant checkpointing supports the tensor-valued
                # visual residual and preserves gradients for both the layer
                # parameters and the visual MLP parameters.  The fallback
                # without ``delta`` avoids passing None through older
                # checkpoint implementations.
                if delta is None:
                    x = checkpoint(layer, x, use_reentrant=False)
                else:
                    x = checkpoint(layer, x, delta, use_reentrant=False)
            else:
                x = layer(x, delta)
        pred = self.translation_head(self.final_norm(x[:, :, 0]))
        return pred[0] if squeeze else pred


__all__ = ["ObjectTranslationTransformer"]
