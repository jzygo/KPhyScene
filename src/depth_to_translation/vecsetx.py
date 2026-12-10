"""Self-contained VecSetX point encoder used by depth-to-translation.

The released VecSetX checkpoint is a point-query VecSet model with 1024
queries, width 1024 and a 32-dimensional normalized bottleneck.  The official
implementation imports ``torch_cluster`` and ``flash_attn`` and does not
expose the query coordinates.  This local implementation keeps the parameter
names and tensor contract compatible with the released checkpoint, while
using PyTorch attention/FPS fallbacks and returning the 1024 query (geometric
anchor) coordinates alongside the encoded vectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class _PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.fn(self.norm(x), **kwargs)


class _GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = x.chunk(2, dim=-1)
        return value * F.gelu(gate)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            _GEGLU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Attention(nn.Module):
    """VecSetX attention with the official state-dict layout.

    The upstream code uses flash-attention and casts q/k/v to bf16. SDPA is
    mathematically equivalent and uses the available fused kernel on CUDA;
    unlike importing the upstream package it also works on CPU-only workers.
    """

    def __init__(self, query_dim: int, context_dim: int | None = None, heads: int = 16, dim_head: int = 64):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = query_dim if context_dim is None else context_dim
        self.heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, mask: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
        del mask
        context = x if context is None else context
        batch, query_count, _ = x.shape
        q = self.to_q(x).reshape(batch, query_count, self.heads, self.dim_head).transpose(1, 2)
        kv = self.to_kv(context).reshape(batch, context.shape[1], 2, self.heads, self.dim_head)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        # Keep CPU execution numerically stable.  CUDA uses the same SDPA API
        # and can select flash/memory-efficient kernels automatically.
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, query_count, self.heads * self.dim_head)
        return self.to_out(out)


class _PointEmbed(nn.Module):
    def __init__(self, hidden_dim: int = 48, dim: int = 128):
        super().__init__()
        if hidden_dim % 6:
            raise ValueError("VecSetX point embedding hidden_dim must be divisible by six")
        self.embedding_dim = hidden_dim
        frequencies = torch.pow(2, torch.arange(hidden_dim // 6)).float() * torch.pi
        basis = torch.stack(
            (
                torch.cat((frequencies, torch.zeros_like(frequencies), torch.zeros_like(frequencies))),
                torch.cat((torch.zeros_like(frequencies), frequencies, torch.zeros_like(frequencies))),
                torch.cat((torch.zeros_like(frequencies), torch.zeros_like(frequencies), frequencies)),
            )
        )
        self.register_buffer("basis", basis)
        self.mlp = nn.Linear(hidden_dim + 3, dim)

    @staticmethod
    def embed(points: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        # The frozen encoder may keep its buffers in BF16 together with its
        # parameters.  FPS intentionally remains FP32, so align the tiny
        # Fourier basis at the point of use instead of requiring matching
        # storage dtypes for the whole preprocessing path.
        basis = basis.to(device=points.device, dtype=points.dtype)
        projection = torch.einsum("bnd,de->bne", points, basis)
        return torch.cat((projection.sin(), projection.cos()), dim=-1)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat((self.embed(points, self.basis), points), dim=-1))


class _NormalizedBottleneck(nn.Module):
    def __init__(self, dim: int, latent_dim: int):
        super().__init__()
        self.post_bottleneck_proj = nn.Linear(latent_dim, dim)
        self.pre_bottleneck_proj = nn.Linear(dim, latent_dim)
        self.pre_bottleneck_norm = nn.LayerNorm(latent_dim, elementwise_affine=False, eps=1e-6)
        self.gamma = nn.Parameter(torch.ones(latent_dim))
        self.beta = nn.Parameter(torch.zeros(latent_dim))

    def pre(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"x": self.pre_bottleneck_norm(self.pre_bottleneck_proj(x))}

    def post(self, x: torch.Tensor) -> torch.Tensor:
        return self.post_bottleneck_proj(x * self.gamma + self.beta)


def _fps(points: torch.Tensor, count: int) -> torch.Tensor:
    """First-point FPS, using a batched CUDA kernel when available.

    Short/empty clouds retain the original repeat/zero padding contract. The
    reference loop remains available on CPU and without torch-cluster. Tied
    farthest points may have a different ordering between the two backends.
    """
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B,N,3]")
    if count < 1:
        raise ValueError("FPS count must be positive")
    batch, number, _ = points.shape
    if number < 1 or batch < 1:
        return torch.zeros((batch, count, 3), dtype=points.dtype, device=points.device)
    if number < count:
        repeats = (count + number - 1) // number
        points = points.repeat(1, repeats, 1)[:, :count]
        number = count
    if number == count:
        return points
    if points.is_cuda:
        try:
            from torch_cluster import fps as cuda_fps
        except (ImportError, OSError):
            pass
        else:
            # Equal-length clouds have known CSR boundaries. Supplying ptr
            # avoids constructing/scattering a B*N batch-assignment tensor.
            flat = points.float().reshape(-1, 3).contiguous()
            indices = cuda_fps(
                flat, ptr=[i * number for i in range(batch + 1)],
                ratio=float(count) / float(number), random_start=False,
            )
            # Floating-point ratio rounding may select an extra point per
            # cloud; trim within each cloud, never across batch boundaries.
            selected = indices.reshape(batch, -1)[:, :count] - (
                torch.arange(batch, device=points.device)[:, None] * number
            )
            if selected.shape[1] != count:
                raise RuntimeError("torch-cluster FPS returned too few VecSetX anchors")
            return points.gather(1, selected[..., None].expand(-1, -1, 3))
    selected = torch.zeros((batch, count), dtype=torch.long, device=points.device)
    distances = torch.full((batch, number), float("inf"), dtype=torch.float32, device=points.device)
    batch_index = torch.arange(batch, device=points.device)
    points_f = points.float()
    for index in range(1, count):
        previous = points_f[batch_index, selected[:, index - 1]]
        distances = torch.minimum(distances, (points_f - previous[:, None]).square().sum(dim=-1))
        selected[:, index] = distances.argmax(dim=-1)
    return points.gather(1, selected[..., None].expand(-1, -1, 3))


class _VecSetAutoEncoder(nn.Module):
    """The point-query encoder portion of the released VecSetX model."""

    def __init__(self, *, depth: int = 24, dim: int = 1024, num_inputs: int = 8192, num_latents: int = 1024, latent_dim: int = 32):
        super().__init__()
        self.num_inputs = int(num_inputs)
        self.num_latents = int(num_latents)
        self.query_type = "point"
        heads = dim // 64
        self.cross_attend_blocks = nn.ModuleList(
            [
                _PreNorm(dim, _Attention(dim, dim, heads=heads, dim_head=64)),
                _PreNorm(dim, _FeedForward(dim)),
            ]
        )
        self.point_embed = _PointEmbed(dim=dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PreNorm(dim, _Attention(dim, heads=heads, dim_head=64)),
                        _PreNorm(dim, _FeedForward(dim)),
                    ]
                )
                for _ in range(depth)
            ]
        )
        # The checkpoint is a full autoencoder.  Keep the decoder modules in
        # the local graph so loading is strict even though depth-to-translation
        # only calls ``encode``.
        self.decoder_cross_attn = _PreNorm(
            dim, _Attention(dim, dim, heads=heads, dim_head=64)
        )
        self.to_outputs = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.bottleneck = _NormalizedBottleneck(dim, latent_dim)

    def encode(self, points: torch.Tensor, *, return_queries: bool = False) -> dict[str, torch.Tensor]:
        if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] != self.num_inputs:
            raise ValueError(f"VecSetX expects [B,{self.num_inputs},3] input")
        anchors = _fps(points, self.num_latents)
        x = self.point_embed(anchors)
        point_embeddings = self.point_embed(points)
        x = self.cross_attend_blocks[0](x, context=point_embeddings) + x
        x = self.cross_attend_blocks[1](x) + x
        encoded = self.bottleneck.pre(x)
        if return_queries:
            encoded["anchors"] = anchors
        return encoded


class LocalVecSetXEncoder(nn.Module):
    """Frozen VecSetX encoder returning tokens and their geometric anchors."""

    token_count = 1024
    token_dim = 32

    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device | str,
        *,
        point_count: int = 8192,
        parameter_dtype: str | torch.dtype | None = None,
    ):
        super().__init__()
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if checkpoint_path.is_dir():
            candidates = sorted(checkpoint_path.glob("*.pth"))
            if not candidates:
                raise FileNotFoundError(f"VecSetX checkpoint directory contains no .pth file: {checkpoint_path}")
            checkpoint_path = next((p for p in candidates if p.name == "checkpoint-110.pth"), candidates[-1])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"VecSetX checkpoint does not exist: {checkpoint_path}")
        self.point_count = int(point_count)
        if self.point_count < self.token_count:
            raise ValueError("point_count must be at least 1024")
        self.model = _VecSetAutoEncoder(num_inputs=self.point_count)
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(f"Invalid VecSetX checkpoint: {checkpoint_path}")
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.model.eval()
        self.device = torch.device(device)
        self.parameter_dtype = self._resolve_parameter_dtype(parameter_dtype)
        self.to(self.device, dtype=self.parameter_dtype)

    def _resolve_parameter_dtype(self, requested: str | torch.dtype | None) -> torch.dtype:
        if requested is None:
            return torch.float32
        if isinstance(requested, torch.dtype):
            dtype = requested
        else:
            value = str(requested).lower()
            if value == "bf16":
                dtype = torch.bfloat16
            elif value == "fp16":
                dtype = torch.float16
            elif value == "fp32":
                dtype = torch.float32
            else:
                raise ValueError(f"Unsupported frozen parameter dtype: {requested!r}")
        if self.device.type != "cuda" and dtype != torch.float32:
            return torch.float32
        return dtype

    def train(self, mode: bool = True) -> "LocalVecSetXEncoder":
        super().train(False)
        self.model.eval()
        return self

    @torch.inference_mode()
    def encode_with_anchors(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("VecSetX input must have shape [B,N,3]")
        points = points.to(self.device, dtype=torch.float32)
        sampled = _fps(points, self.point_count)
        autocast_enabled = self.device.type == "cuda" and self.parameter_dtype != torch.float32
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.parameter_dtype,
            enabled=autocast_enabled,
        ):
            result = self.model.encode(sampled, return_queries=True)
        tokens = result["x"]
        anchors = result["anchors"]
        if tuple(tokens.shape) != (points.shape[0], self.token_count, self.token_dim):
            raise RuntimeError(f"VecSetX returned {tuple(tokens.shape)}, expected {(points.shape[0], self.token_count, self.token_dim)}")
        return tokens.detach(), anchors.detach()

    @torch.inference_mode()
    def forward(self, points: torch.Tensor, *, return_coordinates: bool = False):
        tokens, anchors = self.encode_with_anchors(points)
        return (tokens, anchors) if return_coordinates else tokens

    @torch.inference_mode()
    def encode(self, points: torch.Tensor, *, return_coordinates: bool = False):
        """Compatibility spelling used by VecSetX callers."""
        tokens, anchors = self.encode_with_anchors(points)
        return (tokens, anchors) if return_coordinates else tokens

    encode_with_coordinates = encode_with_anchors


__all__ = ["LocalVecSetXEncoder"]
