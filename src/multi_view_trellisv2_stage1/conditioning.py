"""Small tensor builders shared by training and periodic evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from multi_view_trellisv2_common.raster_geometry import resize_depth, resize_intrinsics

from .dino_grid import trilinear_splat
from .trellis import points_to_occupancy


def active_latent_coords(
    support: torch.Tensor,
    *,
    resolution: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return active latent cells and their TRELLIS.2 serialization order."""

    if support.ndim == 4:
        support = support[None]
    if support.ndim != 5 or support.shape[1] != 1:
        raise ValueError(
            "support must have shape [B,1,R,R,R], got "
            f"{tuple(support.shape)}"
        )
    size = int(support.shape[-1])
    if support.shape[-3:] != (size, size, size):
        raise ValueError(f"support must have cubic spatial dimensions, got {tuple(support.shape)}")
    coordinates: list[torch.Tensor] = []
    for item in support:
        indices = torch.nonzero(item[0] > 0.0, as_tuple=False)
        linear = indices[:, 0] * size * size + indices[:, 1] * size + indices[:, 2]
        order = torch.argsort(linear, stable=True)
        coordinates.append(indices[order].to(torch.long))
    max_count = max(int(item.shape[0]) for item in coordinates)
    if max_count == 0:
        raise ValueError("partial occupancy has no active latent cells")
    mask = torch.zeros((len(coordinates), max_count), dtype=torch.bool, device=support.device)
    flat = torch.full(
        (len(coordinates), max_count, 3),
        size - 1,
        dtype=torch.long,
        device=support.device,
    )
    for index, coords in enumerate(coordinates):
        count = coords.shape[0]
        mask[index, :count] = True
        flat[index, :count] = coords
    return flat, mask


def active_grid_coords(
    visible: torch.Tensor,
    *,
    resolution: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return non-empty grid cells in TRELLIS' dense x-y-z token order.

    The official sparse-structure flow flattens ``[x,y,z]`` with ``z`` as the
    fastest-changing coordinate.  Selecting a flattened visibility raster in
    ascending index order therefore exactly preserves that serialization
    while dropping cells that received no 3D evidence.
    """

    if visible.ndim == 1:
        visible = visible[None]
    size = int(resolution)
    expected = size**3
    if visible.ndim != 2 or visible.shape[1] != expected:
        raise ValueError(
            f"visible must have shape [B,{expected}], got {tuple(visible.shape)}"
        )
    active = visible.bool()
    counts = active.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("every sample must contain at least one non-empty grid cell")
    max_count = int(counts.max().item())
    coords = torch.zeros(
        (active.shape[0], max_count, 3),
        dtype=torch.long,
        device=active.device,
    )
    valid = torch.zeros(
        (active.shape[0], max_count), dtype=torch.bool, device=active.device
    )
    for batch_index in range(active.shape[0]):
        linear = torch.nonzero(active[batch_index], as_tuple=False).flatten()
        count = int(linear.numel())
        coords[batch_index, :count, 0] = linear // (size * size)
        coords[batch_index, :count, 1] = (linear // size) % size
        coords[batch_index, :count, 2] = linear % size
        valid[batch_index, :count] = True
    return coords, valid


def serialize_spatial_coords(
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    resolution: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten variable coordinate lists in TRELLIS.2 x-y-z order."""

    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"coords must have shape [B,N,3], got {tuple(coords.shape)}")
    if valid.shape != coords.shape[:2]:
        raise ValueError("valid must have shape [B,N]")
    size = int(resolution)
    invalid = ~valid
    clamped = coords.clamp(0, size - 1)
    clamped = clamped.masked_fill(invalid[..., None], size - 1)
    linear = (
        clamped[..., 0] * size * size + clamped[..., 1] * size + clamped[..., 2]
    ).to(torch.long)
    linear = linear.masked_fill(invalid, torch.iinfo(torch.long).max)
    order = torch.argsort(linear, dim=1, stable=True)
    sorted_coords = torch.gather(
        clamped, 1, order[..., None].expand(-1, -1, 3)
    ).to(torch.long)
    sorted_valid = torch.gather(valid, 1, order)
    counts = sorted_valid.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("every sample must contain at least one active coordinate")
    return sorted_coords, sorted_valid


def crop_camera(
    intrinsic: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    *,
    output_size: int,
    cover_object: bool = True,
    integer_pixel_centres: bool = False,
) -> dict[str, torch.Tensor | int]:
    """Fit the tight centered square used by TRELLIS.2 and transform ``K``."""

    matrix = torch.as_tensor(intrinsic, dtype=torch.float64)
    valid = torch.as_tensor(mask).bool()
    if matrix.shape != (3, 3) or valid.ndim != 2:
        raise ValueError("intrinsic must be [3,3] and mask must be [H,W]")
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if xs.numel() == 0:
        raise ValueError("cannot crop an empty mask")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    # ``cover_object`` is kept for the legacy public signature.  TRELLIS.2
    # always uses the exact longer inclusive bbox side, without a margin.
    del cover_object
    source = max(x1 - x0, y1 - y0)
    crop_x0 = math.floor((x0 + x1 - source) / 2.0)
    crop_y0 = math.floor((y0 + y1 - source) / 2.0)
    scale = float(output_size) / float(source)
    cropped_k = matrix.clone()
    cropped_k[0, 2] -= float(crop_x0)
    cropped_k[1, 2] -= float(crop_y0)
    cropped_k = resize_intrinsics(
        cropped_k, (source, source), (output_size, output_size),
        integer_pixel_centres=integer_pixel_centres)
    return {
        "intrinsic": cropped_k.float(),
        "scale": torch.tensor(scale, dtype=torch.float32, device=matrix.device),
        "offset": torch.tensor(
            (crop_x0, crop_y0), dtype=torch.float32, device=matrix.device
        ),
        "source_size": source,
        "output_size": int(output_size),
    }


def image_geometry_states(
    depth: torch.Tensor,
    masks: torch.Tensor | Sequence[torch.Tensor],
    camera_from_first: torch.Tensor,
    intrinsics: torch.Tensor,
    center: torch.Tensor,
    scale: torch.Tensor | float,
    *,
    bound: float = 0.5,
    margin: float = 0.1,
    integer_pixel_centres: bool = False,
    image_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Observation-only labels: 0 target visible, 1 known blank, 2 unknown.

    A non-target pixel is blank only if its ray misses the reconstruction
    cube, or the observed first surface lies beyond the entire cube. A
    foreground/in-cube occluder cannot prove absence of the target behind it.
    Invalid depth stays unknown. No full object mesh/silhouette is consulted.
    K is expressed in the RGB raster (image_size, defaulting to mask size).
    Depth uses validity-aware bilinear resizing; instance labels use nearest-exact.
    """
    masks = masks if torch.is_tensor(masks) else torch.stack(list(masks))
    device = masks.device
    if image_size is not None and tuple(masks.shape[-2:]) != tuple(image_size):
        masks = F.interpolate(masks[:, None].float(), size=image_size, mode="nearest-exact")[:, 0]
    masks = masks.bool()
    depth = torch.as_tensor(depth, device=device).float()
    if depth.ndim != 3 or masks.ndim != 3 or len(depth) != len(masks):
        raise ValueError("depth and masks must be [V,H,W] with matching views")
    if depth.shape[-2:] != masks.shape[-2:]:
        depth = resize_depth(depth, tuple(masks.shape[-2:]))
    cameras = torch.as_tensor(camera_from_first, device=device).float()
    k = torch.as_tensor(intrinsics, device=device).float()
    center = torch.as_tensor(center, device=device).float()
    scale = torch.as_tensor(scale, device=device).float().reshape(())
    if not bool(torch.isfinite(scale) & (scale > 0)):
        raise ValueError("object scale must be finite and positive")
    h, w = masks.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    offset = 0.0 if integer_pixel_centres else 0.5
    pixels = torch.stack((x + offset, y + offset, torch.ones_like(x)), -1).float()
    states = torch.full_like(masks, 2, dtype=torch.uint8)
    for view, camera in enumerate(cameras):
        rotation, translation = camera[:3, :3], camera[:3, 3]
        origin = (-rotation.T @ translation - center) / scale
        direction = (pixels @ torch.linalg.inv(k[view]).T) @ rotation / scale
        parallel = direction.abs() < 1e-8
        safe = torch.where(parallel, torch.ones_like(direction), direction)
        a, b = (-bound - origin) / safe, (bound - origin) / safe
        near, far = torch.minimum(a, b), torch.maximum(a, b)
        near = near.masked_fill(parallel, -torch.inf)
        far = far.masked_fill(parallel, torch.inf)
        hit = (far.amin(-1) >= near.amax(-1).clamp_min(0))
        hit &= ~(parallel & (origin.abs() > bound)).any(-1)
        valid_depth = torch.isfinite(depth[view]) & (depth[view] > 0)
        clear = ~hit | (depth[view] > far.amin(-1) + float(margin))
        states[view][valid_depth & clear] = 1
    # An observed instance mask proves visible target even if depth is missing.
    states[masks] = 0
    return states


@dataclass(frozen=True)
class CroppedObjectViews:
    """Visible, object-masked square crops with registered intrinsics."""

    images: torch.Tensor
    masks: torch.Tensor
    intrinsics: torch.Tensor
    view_indices: torch.Tensor
    image_size: torch.Tensor
    states: torch.Tensor | None


def crop_object_views(
    images: torch.Tensor,
    masks: torch.Tensor | Sequence[torch.Tensor | np.ndarray],
    intrinsics: torch.Tensor,
    *,
    output_size: int = 512,
    integer_pixel_centres: bool = False,
    states: torch.Tensor | None = None,
    include_states: bool = True,
) -> CroppedObjectViews:
    """Apply TRELLIS.2's mask-bbox crop to every object-visible view.

    The longer bbox side defines an exact centered square.  Regions outside
    the source raster are zero-padded, and pixels outside the instance mask
    are black just like TRELLIS.2's alpha multiplication.  Intrinsics undergo
    the identical crop/pad/resize transform. ``include_states=False`` skips
    spatial labels without changing RGB, masks or intrinsics.
    """

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [V,3,H,W]")
    views, _, height, width = images.shape
    if intrinsics.shape != (views, 3, 3):
        raise ValueError("intrinsics must have shape [V,3,3]")
    mask_values = (
        [masks[index] for index in range(views)]
        if torch.is_tensor(masks)
        else list(masks)
    )
    if len(mask_values) != views:
        raise ValueError("mask count must match image view count")
    if int(output_size) < 1:
        raise ValueError("output_size must be positive")

    cropped_images: list[torch.Tensor] = []
    cropped_masks: list[torch.Tensor] = []
    cropped_states: list[torch.Tensor] = []
    cropped_intrinsics: list[torch.Tensor] = []
    selected: list[int] = []
    for view_index, mask_value in enumerate(mask_values):
        mask = torch.as_tensor(mask_value, device=images.device).bool()
        if tuple(mask.shape) != (height, width):
            if mask.ndim != 2:
                raise ValueError("each object mask must be a two-dimensional raster")
            mask = F.interpolate(
                mask[None, None].float(), size=(height, width), mode="nearest-exact"
            )[0, 0].bool()
        if not bool(mask.any()):
            continue
        crop = crop_camera(
            intrinsics[view_index], mask, output_size=int(output_size),
            integer_pixel_centres=integer_pixel_centres,
        )
        side = int(crop["source_size"])
        left, top = (int(value) for value in crop["offset"].tolist())
        right, bottom = left + side, top + side
        source_left, source_top = max(left, 0), max(top, 0)
        source_right, source_bottom = min(right, width), min(bottom, height)
        target_left, target_top = source_left - left, source_top - top
        target_right = target_left + source_right - source_left
        target_bottom = target_top + source_bottom - source_top

        square = images.new_zeros((3, side, side))
        square_mask = images.new_zeros((1, side, side))
        object_mask = mask[
            source_top:source_bottom, source_left:source_right
        ].to(images.dtype)
        square[:, target_top:target_bottom, target_left:target_right] = (
            images[
                view_index,
                :,
                source_top:source_bottom,
                source_left:source_right,
            ]
            * object_mask[None]
        )
        square_mask[:, target_top:target_bottom, target_left:target_right] = (
            object_mask[None]
        )
        if include_states:
            square_state = torch.full((1, side, side), 2., device=images.device)
            state = (torch.where(mask, 0, 2) if states is None else states[view_index]).to(images.device)
            if state.shape != mask.shape or not bool(((state >= 0) & (state <= 2)).all()):
                raise ValueError("image states must be labels 0/1/2 in the RGB raster")
            square_state[:, target_top:target_bottom, target_left:target_right] = (
                state[source_top:source_bottom, source_left:source_right])
            cropped_states.append(F.interpolate(
                square_state[None], size=(int(output_size), int(output_size)),
                mode="nearest-exact")[0, 0].to(torch.uint8))
        cropped_images.append(
            F.interpolate(
                square[None].float(),
                size=(int(output_size), int(output_size)),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )[0].clamp_(0.0, 1.0)
        )
        cropped_masks.append(
            F.interpolate(
                square_mask[None],
                size=(int(output_size), int(output_size)),
                mode="nearest-exact",
            )[0, 0]
        )
        cropped_intrinsics.append(crop["intrinsic"].to(images.device))
        selected.append(view_index)

    if not selected:
        raise ValueError("object is not visible in any supplied view")
    return CroppedObjectViews(
        images=torch.stack(cropped_images),
        masks=torch.stack(cropped_masks),
        states=torch.stack(cropped_states) if include_states else None,
        intrinsics=torch.stack(cropped_intrinsics),
        view_indices=torch.tensor(selected, dtype=torch.long, device=images.device),
        image_size=torch.full(
            (len(selected), 2),
            int(output_size),
            dtype=torch.long,
            device=images.device,
        ),
    )


def plucker_patch_rays(
    camera_from_first: torch.Tensor,
    intrinsics: torch.Tensor,
    patch_grid: tuple[int, int],
    *,
    image_size: int | tuple[int, int] | torch.Tensor,
) -> torch.Tensor:
    """Build standard ``(origin x direction, direction)`` rays per patch.

    ``camera_from_first`` maps first-camera points into each view camera.  Its
    transpose rotation therefore maps camera ray directions back to the common
    first-camera frame, and ``-R^T t`` is the corresponding camera origin.
    Patch centres are expressed in the cropped image raster on which the
    supplied intrinsics are defined.

    The historical argument name also accepts ``camera_from_local``: its
    translation is ``(R @ center + t) / scale``, so the returned ray origin
    and moment are in the same object-local frame as the stage1 grid.
    """

    unbatched = camera_from_first.ndim == 3
    if unbatched:
        camera_from_first = camera_from_first[None]
        intrinsics = intrinsics[None]
    if camera_from_first.ndim != 4 or camera_from_first.shape[-2:] != (4, 4):
        raise ValueError("camera_from_first must have shape [B,V,4,4] or [V,4,4]")
    batch, views = camera_from_first.shape[:2]
    if intrinsics.shape != (batch, views, 3, 3):
        raise ValueError("intrinsics must align with camera_from_first")
    patch_height, patch_width = (int(value) for value in patch_grid)
    if min(patch_height, patch_width) < 1:
        raise ValueError("patch_grid must be positive")

    if isinstance(image_size, int):
        sizes = torch.full(
            (batch, views, 2),
            int(image_size),
            device=camera_from_first.device,
            dtype=torch.float32,
        )
    elif isinstance(image_size, tuple):
        sizes = torch.tensor(
            image_size, device=camera_from_first.device, dtype=torch.float32
        ).reshape(1, 1, 2).expand(batch, views, -1)
    else:
        sizes = torch.as_tensor(
            image_size, device=camera_from_first.device, dtype=torch.float32
        )
        if sizes.ndim == 2 and unbatched:
            sizes = sizes[None]
        if sizes.shape == (batch, 2):
            sizes = sizes[:, None].expand(-1, views, -1)
        if sizes.shape != (batch, views, 2):
            raise ValueError("image_size must be scalar, [H,W], [V,2], or [B,V,2]")

    device = camera_from_first.device
    y_fraction = (
        torch.arange(patch_height, device=device, dtype=torch.float32) + 0.5
    ) / float(patch_height)
    x_fraction = (
        torch.arange(patch_width, device=device, dtype=torch.float32) + 0.5
    ) / float(patch_width)
    fraction_y, fraction_x = torch.meshgrid(y_fraction, x_fraction, indexing="ij")
    pixel_x = fraction_x[None, None] * sizes[..., 1, None, None] - 0.5
    pixel_y = fraction_y[None, None] * sizes[..., 0, None, None] - 0.5
    homogeneous = torch.stack(
        (pixel_x, pixel_y, torch.ones_like(pixel_x)), dim=-1
    ).reshape(batch, views, patch_height * patch_width, 3)

    with torch.autocast(device_type=device.type, enabled=False):
        camera = camera_from_first.float()
        intrinsic = intrinsics.float()
        directions_camera = torch.linalg.solve(
            intrinsic,
            homogeneous.float().transpose(-1, -2),
        ).transpose(-1, -2)
        inverse_rotation = camera[..., :3, :3].transpose(-1, -2)
        directions = torch.einsum(
            "bvij,bvnj->bvni", inverse_rotation, directions_camera
        )
        directions = F.normalize(directions, dim=-1, eps=1.0e-8)
        origins = -torch.einsum(
            "bvij,bvj->bvi", inverse_rotation, camera[..., :3, 3]
        )
        moments = torch.linalg.cross(origins[:, :, None, :], directions, dim=-1)
        rays = torch.cat((moments, directions), dim=-1).reshape(
            batch, views, patch_height, patch_width, 6
        )
    return rays[0] if unbatched else rays


@torch.no_grad()
def depth_known_free(
    depth: torch.Tensor,
    camera_from_first: torch.Tensor,
    intrinsics: torch.Tensor,
    center: torch.Tensor,
    scale: torch.Tensor | float,
    *,
    resolution: int = 64,
    bound: float = 0.5,
    margin: float = 0.1,
) -> torch.Tensor:
    """Return [1,1,R,R,R] free-space evidence from full-scene camera-Z depth.

    K uses integer pixel centres, as in NoisyGTGeometry. Every selected view
    contributes, including views in which the target object is occluded.
    Invalid depth, out-of-frame projections and space behind the first hit
    remain unknown. No target mesh or instance-mask complement is consulted.
    """

    device = torch.as_tensor(depth).device
    depth = torch.as_tensor(depth, device=device, dtype=torch.float32)
    cameras = torch.as_tensor(camera_from_first, device=device, dtype=torch.float32)
    intrinsics = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
    center = torch.as_tensor(center, device=device, dtype=torch.float32)
    scale = torch.as_tensor(scale, device=device, dtype=torch.float32)
    size = int(resolution)
    if size < 1 or not math.isfinite(bound) or bound <= 0:
        raise ValueError("resolution and bound must be positive")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("free-space margin must be finite and nonnegative")
    if depth.ndim != 3 or min(depth.shape) < 1:
        raise ValueError("depth must have shape [V,H,W]")
    if cameras.shape != (len(depth), 4, 4) or intrinsics.shape != (len(depth), 3, 3):
        raise ValueError("cameras/intrinsics must match every depth view")
    if center.shape != (3,) or scale.numel() != 1:
        raise ValueError("object frame requires a [3] center and scalar scale")
    if not bool(torch.isfinite(center).all() & torch.isfinite(scale).all() & (scale > 0).all()):
        raise ValueError("object center/scale must be finite and scale positive")
    if not bool(torch.isfinite(cameras).all() & torch.isfinite(intrinsics).all()):
        raise ValueError("cameras/intrinsics must be finite")
    scale = scale.reshape(())
    # Keep projection comparisons in FP32 even when called under autocast.
    with torch.autocast(device_type=device.type, enabled=False):
        axis = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * (2 * bound / size) - bound
        local = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
        first = local * scale + center
        # A voxel centre alone does not certify its whole volume. Keep at
        # least half the voxel diagonal clear of the measured surface.
        clearance = float(margin) + math.sqrt(3) * bound * scale / size
        free = torch.zeros(len(first), device=device, dtype=torch.bool)
        height, width = depth.shape[-2:]
        for raster, camera, intrinsic in zip(depth, cameras, intrinsics):
            camera_points = first @ camera[:3, :3].T + camera[:3, 3]
            projected = camera_points @ intrinsic.T
            pixels = projected[:, :2] / projected[:, 2:].clamp_min(1e-8)
            inside = (
                torch.isfinite(pixels).all(dim=-1)
                & (camera_points[:, 2] > 0)
                & (pixels[:, 0] >= -0.5) & (pixels[:, 0] < width - 0.5)
                & (pixels[:, 1] >= -0.5) & (pixels[:, 1] < height - 0.5)
            )
            # Index only valid projections; NaN/Inf and out-of-frame pixels
            # must never become evidence through clamping to an image edge.
            ids = torch.nonzero(inside, as_tuple=False).flatten()
            uv = torch.floor(pixels[ids] + 0.5).long()
            measured = raster[uv[:, 1], uv[:, 0]]
            free[ids] |= (
                torch.isfinite(measured) & (measured > 0)
                & (camera_points[ids, 2] + clearance < measured)
            )
        return free.reshape(1, 1, size, size, size)


def geometry_state_masks(
    partial_occupancy: torch.Tensor,
    known_free: torch.Tensor | None,
    *,
    latent_resolution: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared surface/free/known masks for conditioning and source mixing.

    A coarse cell is free only if ALL its fine cells are free. Observed
    surface wins conflicts, including disagreements between noisy views.
    Missing legacy evidence means unknown, never free.
    """

    if partial_occupancy.ndim != 5 or partial_occupancy.shape[1] != 1:
        raise ValueError("partial occupancy must have shape [B,1,R,R,R]")
    size = int(partial_occupancy.shape[-1])
    latent_resolution = int(latent_resolution)
    if size < 1 or partial_occupancy.shape[-3:] != (size, size, size) or latent_resolution < 1 or size % latent_resolution:
        raise ValueError("occupancy resolution must be a multiple of latent resolution")
    stride = size // latent_resolution
    surface = F.max_pool3d(partial_occupancy.float(), stride, stride).clamp(0, 1)
    if known_free is None:
        free = torch.zeros_like(surface)
    else:
        known_free = torch.as_tensor(known_free, device=surface.device)
        if known_free.shape != partial_occupancy.shape:
            raise ValueError("known_free must match partial occupancy shape")
        free = 1 - F.max_pool3d((~known_free.bool()).float(), stride, stride)
        free = free * (surface == 0)
    return surface, free, (surface + free).clamp(0, 1)


def object_occupancies(
    obj: Any,
    *,
    resolution: int = 64,
    bound: float = 0.5,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``[1,1,R,R,R]`` full and partial occupancy tensors."""

    target_coords = getattr(obj, "full_voxel_coords", None)
    if target_coords is not None:
        if (int(obj.full_voxel_resolution) != int(resolution)
                or float(obj.full_voxel_bound) != float(bound)):
            raise ValueError("mesh target grid does not match requested occupancy grid")
        coords = torch.as_tensor(target_coords, dtype=torch.long, device=device)
        if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords):
            raise ValueError("mesh target coordinates must be nonempty [N,3]")
        if bool(((coords < 0) | (coords >= resolution)).any()):
            raise ValueError("mesh target coordinates are outside the occupancy grid")
        full = torch.zeros((1, 1, resolution, resolution, resolution), device=device)
        full[0, 0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    else:
        # Legacy diagnostic objects and inference-only objects have no mesh
        # target. Fresh Stage1Dataset training/evaluation objects always do.
        full = points_to_occupancy(
            torch.as_tensor(obj.full_local, dtype=torch.float32, device=device),
            resolution=int(resolution),
            bounds=(-float(bound), float(bound)),
            dtype=torch.float32,
        )
    partial = points_to_occupancy(
        torch.as_tensor(obj.partial_local, dtype=torch.float32, device=device),
        resolution=int(resolution),
        bounds=(-float(bound), float(bound)),
        dtype=torch.float32,
    )
    if full.ndim == 4:  # [1,R,R,R] from a single point set
        full = full[None]
    if partial.ndim == 4:
        partial = partial[None]
    return full, partial


def build_grid_evidence(
    obj: Any,
    *,
    grid_size: int = 16,
    feature_dim: int = 1024,
    bounds: tuple[float, float] = (-0.5, 0.5),
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splat each view's local DINO features onto the latent grid.

    The returned tensors are ``view_features=[V,G³,D]`` and
    ``visible=[V,G³]``.  Empty/legacy feature records become a single neutral
    view, keeping the flow path usable for old cached samples.
    """

    points_by_view = list(getattr(obj, "dino_points_by_view", ()) or ())
    features_by_view = list(getattr(obj, "dino_features_by_view", ()) or ())
    visible_by_view = list(getattr(obj, "dino_visible_by_view", ()) or ())
    count = min(len(points_by_view), len(features_by_view))
    grids: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for index in range(count):
        points = torch.as_tensor(points_by_view[index], dtype=torch.float32, device=device)
        features = torch.as_tensor(features_by_view[index], dtype=torch.float32, device=device)
        if points.ndim != 2 or features.ndim != 2 or points.shape[0] != features.shape[0]:
            continue
        if features.shape[-1] < int(feature_dim):
            features = torch.nn.functional.pad(features, (0, int(feature_dim) - features.shape[-1]))
        elif features.shape[-1] > int(feature_dim):
            features = features[:, : int(feature_dim)]
        if index < len(visible_by_view):
            visible_points = torch.as_tensor(visible_by_view[index], dtype=torch.bool, device=device).reshape(-1)
            if visible_points.numel() == points.shape[0]:
                points = points[visible_points]
                features = features[visible_points]
        grid, visible, _ = trilinear_splat(
            points,
            features,
            grid_size=int(grid_size),
            bounds=bounds,
        )
        grids.append(grid)
        masks.append(visible)
    if not grids:
        grids = [torch.zeros((int(grid_size) ** 3, int(feature_dim)), device=device)]
        masks = [torch.zeros((int(grid_size) ** 3,), dtype=torch.bool, device=device)]
    return torch.stack(grids), torch.stack(masks)


def object_visual_evidence(
    obj: Any,
    *,
    device: torch.device | str,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor] | None]:
    """Stack cropped evidence with first-camera and object-local extrinsics.

    Keep the original camera for downstream consumers.  Stage1 uses
    camera_from_local so image rays and the local 3D grid share a frame.
    """

    feature_maps = list(getattr(obj, "image_tokens_by_view", ()) or ())
    camera_records = list(getattr(obj, "camera_tokens_by_view", ()) or ())
    if len(feature_maps) != len(camera_records):
        raise ValueError(
            "visual feature/camera view counts differ: "
            f"{len(feature_maps)} != {len(camera_records)}"
        )
    count = len(feature_maps)
    if count == 0:
        return None, None
    required = ("intrinsic", "camera_from_first", "visible", "image_size")
    for index, record in enumerate(camera_records[:count]):
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(
                f"visual camera {index} is missing {', '.join(missing)}"
            )
    features = torch.stack(
        [torch.as_tensor(value) for value in feature_maps[:count]], dim=0
    ).to(device)
    cameras = {
        key: torch.stack(
            [torch.as_tensor(record[key]) for record in camera_records[:count]],
            dim=0,
        ).to(device)
        for key in required
    }
    center = torch.as_tensor(obj.predicted_center_da3, device=device, dtype=torch.float32)
    scale = torch.as_tensor(obj.partial_scale, device=device, dtype=torch.float32)
    if center.shape != (3,) or scale.numel() != 1:
        raise ValueError("object frame requires a [3] center and a scalar scale")
    scale = scale.reshape(())
    if not bool(torch.isfinite(center).all() & torch.isfinite(scale) & (scale > 0)):
        raise ValueError("object frame center/scale must be finite and scale positive")
    # p_first = scale * p_local + center.  Express camera coordinates in
    # units of that same scale to keep R orthonormal:
    # p_camera / scale = R * p_local + (R * center + t) / scale.
    # Perspective projection is unchanged and -R.T @ t_local becomes
    # (origin_first - center) / scale, as required for local Plucker rays.
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        local_camera = cameras["camera_from_first"].float().clone()
        local_camera[:, :3, 3] = (
            local_camera[:, :3, :3] @ center + local_camera[:, :3, 3]
        ) / scale
    cameras["camera_from_local"] = local_camera
    for key in ("mask", "image_states", "prefix_tokens"):
        if all(key in record for record in camera_records[:count]):
            cameras[key] = torch.stack([
                torch.as_tensor(record[key]) for record in camera_records[:count]
            ]).to(device)

    return features, cameras


__all__ = [
    "CroppedObjectViews",
    "active_grid_coords",
    "active_latent_coords",
    "build_grid_evidence",
    "crop_camera",
    "crop_object_views",
    "image_geometry_states",
    "object_occupancies",
    "depth_known_free",
    "geometry_state_masks",
    "object_visual_evidence",
    "plucker_patch_rays",
    "serialize_spatial_coords",
]
