"""Deterministic filtering for depth point-cloud diagnostics and stage1 frames."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


_DEPTH_OUTLIER_BOUNDARY_QUANTILE = 1.0e-3
_DEPTH_OUTLIER_MIN_NEIGHBORS = 16
_DEPTH_OUTLIER_MIN_INPUT_POINTS = 1024
_DEPTH_OUTLIER_VOXEL_RESOLUTION = 128



def _remove_depth_point_cloud_outliers(points: torch.Tensor) -> torch.Tensor:
    """Remove isolated points from an unprojected ``[N, 3]`` depth cloud.

    A dense k-nearest-neighbor pass is too expensive for multi-view depth
    clouds, which can contain hundreds of thousands of points.  Instead,
    points are binned into an adaptive voxel grid and retained only when the
    surrounding 3x3x3 voxel neighborhood contains at least a small number of
    points.  A robust quantile box prevents a few extreme coordinates from
    stretching the grid and hiding sparse outliers at its boundary.

    The filter is deliberately conservative for small clouds.
    """

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape [N,3], got {tuple(points.shape)}")
    finite = torch.isfinite(points).all(dim=-1)
    points = points[finite].detach().float()
    point_count = int(points.shape[0])
    if point_count < _DEPTH_OUTLIER_MIN_INPUT_POINTS:
        return points

    quantile = _DEPTH_OUTLIER_BOUNDARY_QUANTILE
    quantiles = torch.tensor((quantile, 1.0 - quantile), device=points.device)
    low, high = torch.quantile(points, quantiles, dim=0)
    span = (high - low).clamp_min(torch.finfo(points.dtype).eps)
    # Use a smaller grid for small clouds so a normal sparse cloud is not
    # incorrectly classified as a collection of isolated points.
    resolution = min(
        _DEPTH_OUTLIER_VOXEL_RESOLUTION,
        max(16, int(round(point_count ** (1.0 / 3.0) * 2.0))),
    )
    voxel = torch.floor((points - low) / span * resolution).to(dtype=torch.long)
    inside = (voxel >= 0).all(dim=-1) & (voxel < resolution).all(dim=-1)
    clipped = voxel.clamp(0, resolution - 1)
    linear = (
        clipped[:, 0] * resolution * resolution
        + clipped[:, 1] * resolution
        + clipped[:, 2]
    )
    occupancy = torch.bincount(
        linear, minlength=resolution * resolution * resolution
    ).reshape(resolution, resolution, resolution)
    neighborhood = torch.zeros_like(occupancy)
    for delta_x in (-1, 0, 1):
        for delta_y in (-1, 0, 1):
            for delta_z in (-1, 0, 1):
                source_x = slice(max(0, -delta_x), min(resolution, resolution - delta_x))
                source_y = slice(max(0, -delta_y), min(resolution, resolution - delta_y))
                source_z = slice(max(0, -delta_z), min(resolution, resolution - delta_z))
                target_x = slice(max(0, delta_x), min(resolution, resolution + delta_x))
                target_y = slice(max(0, delta_y), min(resolution, resolution + delta_y))
                target_z = slice(max(0, delta_z), min(resolution, resolution + delta_z))
                neighborhood[target_x, target_y, target_z] += occupancy[
                    source_x, source_y, source_z
                ]
    local_count = neighborhood[clipped[:, 0], clipped[:, 1], clipped[:, 2]]
    keep = inside & (local_count >= _DEPTH_OUTLIER_MIN_NEIGHBORS)
    retained = points[keep]
    return retained


@torch.no_grad()
def filter_partial_cloud_contradictions(
    points_first: Any,
    depth: Any | None,
    masks: Any | None,
    camera_from_first: Any | None,
    intrinsics: Any | None,
    *,
    mask_id: int,
    min_points: int = 32,
    sliver_min_reference_pixels: int = 256,
    sliver_max_fraction: float = 0.02,
    sliver_max_pixels: int = 64,
    free_space_margin: float = 0.20,
    mask_dilation_radius: int = 4,
) -> torch.Tensor:
    """Remove multi-view physically contradictory points from a partial cloud.

    Applied strictly to Stage-1/2/3 ``partial_da3`` frame construction so the
    frozen DTT centre predictor and full-scene ``depth_known_free`` evidence
    receive unchanged inputs.  Two zero-over-shrinking rules are enforced when
    at least two views are available:

    1. Sliver-view exclusion: when the largest visible view has at least
       ``sliver_min_reference_pixels`` valid-depth mask pixels, points that
       originate exclusively from tiny occluded sliver views
       (``< sliver_max_fraction * max_pixels`` and ``< sliver_max_pixels``) are
       dropped.
    2. Multi-view free-space consistency: points projecting more than
       ``free_space_margin`` metres in front of the conservative 3x3 minimum
       measured depth of another view, outside that view's dilated instance
       mask, are ghost points from foreground occluder bleeding and are dropped.

    Each rule independently falls back to its input cloud if fewer than
    ``min_points`` points would remain.
    """

    raw = points_first if torch.is_tensor(points_first) else torch.as_tensor(points_first, dtype=torch.float32)
    orig_device, orig_dtype = raw.device, raw.dtype
    if raw.ndim != 2 or raw.shape[-1] != 3 or len(raw) == 0:
        return raw
    if depth is None or masks is None or camera_from_first is None or intrinsics is None:
        return raw

    points = raw.detach().to(device="cpu", dtype=torch.float32)
    finite_pts = torch.isfinite(points).all(dim=-1)
    if not bool(finite_pts.all()):
        points = points[finite_pts]
    floor_count = max(1, int(min_points))
    if len(points) < floor_count:
        return raw

    depth_cpu = torch.as_tensor(depth).detach().to(device="cpu", dtype=torch.float32)
    if depth_cpu.ndim != 3 or len(depth_cpu) < 2 or min(depth_cpu.shape[-2:]) < 1:
        return raw

    views, height, width = int(depth_cpu.shape[0]), int(depth_cpu.shape[1]), int(depth_cpu.shape[2])
    if torch.is_tensor(masks):
        fg_masks = (masks.detach().to(device="cpu") == int(mask_id))
    else:
        fg_masks = torch.from_numpy(np.asarray(masks) == int(mask_id))
    if fg_masks.ndim != 3 or len(fg_masks) != views:
        return raw

    cameras = torch.as_tensor(camera_from_first).detach().to(device="cpu", dtype=torch.float32)
    k = torch.as_tensor(intrinsics).detach().to(device="cpu", dtype=torch.float32)
    if cameras.shape != (views, 4, 4) or k.shape != (views, 3, 3):
        return raw
    if not bool(torch.isfinite(cameras).all() & torch.isfinite(k).all()):
        return raw

    if tuple(fg_masks.shape[-2:]) != (height, width):
        fg_masks = (
            F.interpolate(
                fg_masks[:, None].float(),
                size=(height, width),
                mode="nearest-exact",
            )[:, 0]
            > 0.5
        )

    valid_depth = torch.isfinite(depth_cpu) & (depth_cpu > 0.0)
    view_pixels = (fg_masks & valid_depth).sum(dim=(-2, -1))
    max_pixels = int(view_pixels.max().item())

    # Rule 1: ignore points supported only by extreme occluded sliver views.
    if max_pixels >= int(sliver_min_reference_pixels):
        sliver_limit = min(float(sliver_max_pixels), float(sliver_max_fraction) * float(max_pixels))
        is_sliver = (view_pixels > 0) & (view_pixels.float() < sliver_limit)
        non_sliver = (view_pixels > 0) & (~is_sliver)
        if bool(is_sliver.any()) and bool(non_sliver.any()):
            supported = torch.zeros(len(points), dtype=torch.bool)
            for v in torch.nonzero(non_sliver, as_tuple=False).flatten().tolist():
                cam_pts = points @ cameras[v, :3, :3].T + cameras[v, :3, 3]
                proj = cam_pts @ k[v].T
                pix = proj[:, :2] / proj[:, 2:].clamp_min(1.0e-8)
                inside = (
                    torch.isfinite(pix).all(dim=-1)
                    & (cam_pts[:, 2] > 1.0e-4)
                    & (pix[:, 0] >= -0.5) & (pix[:, 0] < width - 0.5)
                    & (pix[:, 1] >= -0.5) & (pix[:, 1] < height - 0.5)
                )
                ids = torch.nonzero(inside, as_tuple=False).flatten()
                if ids.numel() == 0:
                    continue
                uv = torch.floor(pix[ids] + 0.5).long()
                ux, uy = uv[:, 0], uv[:, 1]
                fg_3x3 = F.max_pool2d(fg_masks[v : v + 1, None].float(), kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
                d_clean = torch.where(valid_depth[v], depth_cpu[v], 0.0)[None, None]
                d_max_3x3 = F.max_pool2d(d_clean, kernel_size=3, stride=1, padding=1)[0, 0]
                d_inf = torch.where(valid_depth[v], depth_cpu[v], torch.inf)[None, None]
                d_min_3x3 = -F.max_pool2d(-d_inf, kernel_size=3, stride=1, padding=1)[0, 0]
                z = cam_pts[ids, 2]
                tol = torch.clamp(0.015 * z, min=0.02)
                matched = (
                    fg_3x3[uy, ux]
                    & (z >= d_min_3x3[uy, ux] - tol)
                    & (z <= d_max_3x3[uy, ux] + tol)
                )
                supported[ids] |= matched
            if int(supported.sum().item()) >= floor_count:
                points = points[supported]

    # Rule 2: multi-view free-space consistency check against occluder ghost points.
    radius = max(0, int(mask_dilation_radius))
    kernel = 2 * radius + 1
    dilated_fg = (
        F.max_pool2d(fg_masks[:, None].float(), kernel_size=kernel, stride=1, padding=radius)[:, 0] > 0.5
        if radius > 0
        else fg_masks
    )
    d_inf_all = torch.where(valid_depth, depth_cpu, torch.inf)[:, None]
    d_min_3x3_all = -F.max_pool2d(-d_inf_all, kernel_size=3, stride=1, padding=1)[:, 0]
    all_valid_3x3 = F.max_pool2d((~valid_depth)[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0] < 0.5

    margin = float(free_space_margin)
    contradicted = torch.zeros(len(points), dtype=torch.bool)
    for v in range(views):
        cam_pts = points @ cameras[v, :3, :3].T + cameras[v, :3, 3]
        proj = cam_pts @ k[v].T
        pix = proj[:, :2] / proj[:, 2:].clamp_min(1.0e-8)
        inside = (
            torch.isfinite(pix).all(dim=-1)
            & (cam_pts[:, 2] > 1.0e-4)
            & (pix[:, 0] >= -0.5) & (pix[:, 0] < width - 0.5)
            & (pix[:, 1] >= -0.5) & (pix[:, 1] < height - 0.5)
        )
        ids = torch.nonzero(inside, as_tuple=False).flatten()
        if ids.numel() == 0:
            continue
        uv = torch.floor(pix[ids] + 0.5).long()
        ux, uy = uv[:, 0], uv[:, 1]
        in_empty_air = (
            all_valid_3x3[v, uy, ux]
            & (~dilated_fg[v, uy, ux])
            & (cam_pts[ids, 2] + margin < d_min_3x3_all[v, uy, ux])
        )
        contradicted[ids] |= in_empty_air

    keep = ~contradicted
    if int(keep.sum().item()) >= floor_count:
        points = points[keep]

    return points.to(device=orig_device, dtype=orig_dtype)


__all__ = [
    "_remove_depth_point_cloud_outliers",
    "filter_partial_cloud_contradictions",
]


