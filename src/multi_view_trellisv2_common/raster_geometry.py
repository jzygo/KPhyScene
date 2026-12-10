"""Raster transforms with integer pixel centres and explicit invalid depth."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def resize_intrinsics(intrinsics, source_size, target_size, *, integer_pixel_centres=True):
    """Transform K with the same half-pixel mapping as align_corners=False.

    Internal geometry uses integer centres: u' = (u + .5) * scale - .5.
    The optional edge-coordinate mode supports legacy visual callers.
    """
    result = intrinsics.clone()
    if integer_pixel_centres:
        result[..., :2, 2] += 0.5
    result[..., 0, :] *= float(target_size[1]) / float(source_size[1])
    result[..., 1, :] *= float(target_size[0]) / float(source_size[0])
    if integer_pixel_centres:
        result[..., :2, 2] -= 0.5
    return result


def resize_depth(depth: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear depth resize without mixing invalid zeros into valid surfaces.

    Validity follows nearest-exact pixel centres; invalid source regions stay
    invalid. Only predicted depths contribute to interpolated values.
    """
    valid = torch.isfinite(depth) & (depth > 0)
    clean = torch.where(valid, depth.float(), 0.)
    if tuple(depth.shape[-2:]) == tuple(size):
        return clean
    flat = clean.reshape(-1, 1, *depth.shape[-2:])
    weights = valid.reshape_as(flat).float()
    numerator = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
    denominator = F.interpolate(weights, size=size, mode="bilinear", align_corners=False)
    supported = F.interpolate(weights, size=size, mode="nearest-exact") > 0.5
    result = torch.where(supported, numerator / denominator.clamp_min(1e-8), 0.)
    return result.reshape(*depth.shape[:-2], *size)


def sample_depth(depth: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Sample [N,1,H,W] depth at an align_corners=True grid, preserving holes."""
    valid = torch.isfinite(depth) & (depth > 0)
    numerator = F.grid_sample(torch.where(valid, depth, 0.), grid, align_corners=True)
    denominator = F.grid_sample(valid.float(), grid, align_corners=True)
    supported = F.grid_sample(valid.float(), grid, mode="nearest", align_corners=True) > 0.5
    return torch.where(supported, numerator / denominator.clamp_min(1e-8), 0.)
