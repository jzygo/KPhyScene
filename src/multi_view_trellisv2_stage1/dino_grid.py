"""DINOv3 features attached to the TRELLIS 16³ grid.

The implementation deliberately keeps geometry arithmetic in fp32 and makes
the two interpolation operations explicit:

* image features are sampled at projected pixels;
* each observation is *trilinearly splatted* to the eight neighbouring 3-D
  grid cells.

The latter is the differentiable counterpart of trilinear interpolation and
avoids nearest-voxel aliasing at object boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GridFeatureResult:
    """Aggregated grid feature and diagnostics."""

    features: torch.Tensor  # [G³,D] or [B,G³,D]
    visible: torch.Tensor  # [G³] or [B,G³]
    mean: torch.Tensor  # [G³,A] or [B,G³,A]
    variance: torch.Tensor  # [G³,A] or [B,G³,A]
    view_weights: torch.Tensor  # [V,G³] or [B,V,G³]

    @property
    def sigma(self) -> torch.Tensor:
        """Per-channel standard deviation used by the confidence MLP."""

        return (self.variance + 1.0e-6).sqrt()


def sample_patch_features(
    patch_maps: torch.Tensor,
    pixels: torch.Tensor,
    image_size: tuple[int, int] | None = None,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Sample a DINO patch map at image pixels.

    Parameters
    ----------
    patch_maps:
        ``[V,Hp,Wp,D]`` dense patch features.
    pixels:
        ``[V,P,2]`` coordinates in ``(u,v)`` image pixels.  Coordinates may
        be outside the image; those samples are returned as zeros.
    image_size:
        ``(height,width)`` of the raster used for ``pixels``.  If omitted,
        the patch-map raster (``Hp*16,Wp*16``) is used.
    """

    if patch_maps.ndim != 4:
        raise ValueError("patch_maps must have shape [V,Hp,Wp,D]")
    if pixels.ndim != 3 or pixels.shape[-1] != 2:
        raise ValueError("pixels must have shape [V,P,2]")
    if pixels.shape[0] != patch_maps.shape[0]:
        raise ValueError("patch_maps and pixels have different view counts")
    views, patch_h, patch_w, dim = patch_maps.shape
    if image_size is None:
        image_h, image_w = patch_h, patch_w
    else:
        image_h, image_w = (int(image_size[0]), int(image_size[1]))
    if image_h < 1 or image_w < 1:
        raise ValueError("image_size must be positive")
    # grid_sample uses normalized coordinates.  The image-to-patch mapping is
    # affine and remains correct when the DINO input was cropped to a multiple
    # of the patch size.
    grid = torch.stack(
        (
            pixels[..., 0] / max(image_w - 1, 1) * 2.0 - 1.0,
            pixels[..., 1] / max(image_h - 1, 1) * 2.0 - 1.0,
        ),
        dim=-1,
    )
    maps = patch_maps.permute(0, 3, 1, 2).float()
    sampled = F.grid_sample(
        maps,
        grid.reshape(views, -1, 1, 2).to(dtype=maps.dtype),
        mode=mode,
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled.squeeze(-1).permute(0, 2, 1).to(dtype=patch_maps.dtype)


def trilinear_splat(
    points: torch.Tensor,
    features: torch.Tensor,
    *,
    grid_size: int = 16,
    bounds: tuple[float, float] = (-0.5, 0.5),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splat point features to a regular grid using eight-cell weights.

    Returns ``(grid, visible, weight_sum)`` where ``grid`` is flattened as
    ``[grid_size**3, feature_dim]`` in ``x,y,z`` order.  Points outside the
    closed bounds are ignored.  At the upper boundary the coordinate is
    clamped to the final cell, so no out-of-range neighbour is generated.
    """

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must have shape [P,3]")
    if features.ndim != 2 or features.shape[0] != points.shape[0]:
        raise ValueError("features must have shape [P,D] aligned with points")
    size = int(grid_size)
    if size < 1:
        raise ValueError("grid_size must be positive")
    lo, hi = (float(bounds[0]), float(bounds[1]))
    if not hi > lo:
        raise ValueError("bounds must be increasing")
    dim = int(features.shape[-1])
    grid = torch.zeros((size * size * size, dim), device=features.device, dtype=features.dtype)
    weights = torch.zeros((size * size * size,), device=features.device, dtype=features.dtype)
    if points.numel() == 0:
        return grid, weights > 0, weights

    finite = torch.isfinite(points).all(dim=-1) & torch.isfinite(features).all(dim=-1)
    inside = finite & (points >= lo).all(dim=-1) & (points <= hi).all(dim=-1)
    if not bool(inside.any()):
        return grid, weights > 0, weights
    p = points[inside].float()
    f = features[inside]
    # Match occupancy cell centres: lo + (index + .5) * extent / size.
    q = ((p - lo) / (hi - lo) * float(size) - 0.5).clamp(0.0, float(size - 1))
    base = torch.floor(q).long()
    frac = q - base.float()
    # At q == size-1, force the base to the final cell and the fractional part
    # to zero; this makes the boundary behavior deterministic.
    upper = base >= size - 1
    base = base.clamp(max=size - 1)
    frac = torch.where(upper, torch.zeros_like(frac), frac)

    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                coeff = (
                    (frac[:, 0] if ox else 1.0 - frac[:, 0])
                    * (frac[:, 1] if oy else 1.0 - frac[:, 1])
                    * (frac[:, 2] if oz else 1.0 - frac[:, 2])
                )
                index = base + torch.tensor((ox, oy, oz), device=base.device)
                valid = (index < size).all(dim=-1) & (coeff > 0)
                if not bool(valid.any()):
                    continue
                index = index[valid]
                coeff = coeff[valid].to(dtype=features.dtype)
                linear = index[:, 0] * size * size + index[:, 1] * size + index[:, 2]
                grid.index_add_(0, linear, f[valid] * coeff[:, None])
                weights.index_add_(0, linear, coeff)
    visible = weights > torch.finfo(weights.dtype).eps
    grid = grid / weights.clamp_min(torch.finfo(weights.dtype).eps)[:, None]
    return grid, visible, weights


def splat_multiview(
    points_by_view: Sequence[torch.Tensor],
    features_by_view: Sequence[torch.Tensor],
    *,
    grid_size: int = 16,
    bounds: tuple[float, float] = (-0.5, 0.5),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply :func:`trilinear_splat` independently to every view."""

    if len(points_by_view) != len(features_by_view):
        raise ValueError("points/features view counts differ")
    if not points_by_view:
        raise ValueError("at least one view is required")
    grids, visible, weights = [], [], []
    for points, features in zip(points_by_view, features_by_view):
        grid, mask, weight = trilinear_splat(
            points, features, grid_size=grid_size, bounds=bounds
        )
        grids.append(grid)
        visible.append(mask)
        weights.append(weight)
    return torch.stack(grids), torch.stack(visible), torch.stack(weights)


class GridFeatureAggregator(nn.Module):
    """Learn confidence-weighted multi-view aggregation per grid cell.

    The score MLP sees exactly ``[f_i, mu, sigma]`` (sigma is the per-channel
    standard deviation).  A separate value MLP
    gives the adapter enough capacity to remove view-specific appearance
    noise while the masked softmax learns which observations are trustworthy.
    """

    def __init__(
        self,
        feature_dim: int = 1024,
        aggregate_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.aggregate_dim = int(aggregate_dim)
        self.output_dim = int(output_dim)
        self.feature_projection = nn.Linear(self.feature_dim, self.aggregate_dim)
        stats_dim = self.aggregate_dim * 3
        self.value_mlp = nn.Sequential(
            nn.Linear(stats_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.output_dim),
        )
        self.score_mlp = nn.Sequential(
            nn.Linear(stats_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        self.mean_projection = nn.Linear(self.aggregate_dim, self.output_dim)

    def _forward_implementation(
        self,
        view_features: torch.Tensor,
        visible: torch.Tensor,
    ) -> GridFeatureResult:
        unbatched = view_features.ndim == 3
        if unbatched:
            view_features = view_features[None]
            visible = visible[None]
        if view_features.ndim != 4:
            raise ValueError("view_features must have shape [V,G,D] or [B,V,G,D]")
        if visible.shape != view_features.shape[:3]:
            raise ValueError("visible must have shape [V,G] or [B,V,G]")
        projected = self.feature_projection(view_features.float())
        mask = visible.bool()
        weights = mask.to(dtype=projected.dtype)
        count = weights.sum(dim=1).clamp_min(1.0)[..., None]
        mean = (projected * weights[..., None]).sum(dim=1) / count
        variance = (
            (projected - mean[:, None]).square() * weights[..., None]
        ).sum(dim=1) / count
        sigma = (variance + 1.0e-6).sqrt()
        stats = torch.cat(
            (
                projected,
                mean[:, None].expand_as(projected),
                sigma[:, None].expand_as(projected),
            ),
            dim=-1,
        )
        # ``softmax([-inf, ...])`` is NaN when a grid cell is unseen in every
        # view. Keep those cells finite so the explicit ``has_view`` branch
        # below can return a neutral feature without poisoning the batch (or
        # its gradients).
        raw_logits = self.score_mlp(stats).squeeze(-1)
        logits = torch.where(mask, raw_logits, torch.zeros_like(raw_logits))
        logits = logits.masked_fill(~mask, -torch.finfo(logits.dtype).max)
        alpha = torch.softmax(logits, dim=1)
        alpha = torch.where(mask, alpha, torch.zeros_like(alpha))
        values = self.value_mlp(stats)
        pooled = self.mean_projection(mean) + (values * alpha[..., None]).sum(dim=1)
        has_view = mask.any(dim=1)
        pooled = torch.where(has_view[..., None], pooled, torch.zeros_like(pooled))
        result = GridFeatureResult(
            features=pooled,
            visible=has_view,
            mean=mean,
            variance=variance,
            view_weights=alpha,
        )
        if not unbatched:
            return result
        return GridFeatureResult(
            features=result.features[0],
            visible=result.visible[0],
            mean=result.mean[0],
            variance=result.variance[0],
            view_weights=result.view_weights[0],
        )

    def _forward(self, view_features: torch.Tensor, visible: torch.Tensor) -> GridFeatureResult:
        return self._forward_implementation(view_features, visible)

    def forward(self, view_features: torch.Tensor, visible: torch.Tensor) -> GridFeatureResult:
        if view_features.ndim == 4:
            return self._forward_implementation(view_features, visible)
        if view_features.ndim == 3:
            return self._forward_implementation(view_features, visible)
        raise ValueError("view_features must have shape [V,G,D] or [B,V,G,D]")


def unproject_masked_depth(
    depth: torch.Tensor,
    mask: torch.Tensor,
    intrinsic: torch.Tensor,
    camera_from_first: torch.Tensor,
    *,
    max_points: int = 4096,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unproject one depth/mask view and return first-camera points/pixels."""

    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("depth and mask must be [H,W] with matching shape")
    h, w = depth.shape
    valid = mask.bool() & torch.isfinite(depth) & (depth > 1.0e-6)
    y, x = valid.nonzero(as_tuple=True)
    if x.numel() == 0:
        return depth.new_zeros((0, 3), dtype=torch.float32), depth.new_zeros((0, 2), dtype=torch.float32)
    if max_points > 0 and x.numel() > int(max_points):
        keep = torch.randperm(x.numel(), generator=generator, device=x.device)[: int(max_points)]
        x, y = x[keep], y[keep]
    z = depth[y, x].float()
    k = intrinsic.float()
    camera = torch.stack(
        (
            (x.float() - k[0, 2]) * z / k[0, 0].clamp_min(1.0e-6),
            (y.float() - k[1, 2]) * z / k[1, 1].clamp_min(1.0e-6),
            z,
        ),
        dim=-1,
    )
    r = camera_from_first[:3, :3].float()
    t = camera_from_first[:3, 3].float()
    first = (camera - t) @ r
    return first, torch.stack((x.float(), y.float()), dim=-1)


__all__ = [
    "GridFeatureAggregator",
    "GridFeatureResult",
    "sample_patch_features",
    "splat_multiview",
    "trilinear_splat",
    "unproject_masked_depth",
]
