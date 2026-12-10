"""DINOv3 patch extraction and occlusion-aware anchor feature pooling."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from multi_view_trellisv2_common.raster_geometry import sample_depth


def _resolve_parameter_dtype(
    device: torch.device | str,
    requested: str | torch.dtype | None,
) -> torch.dtype:
    """Resolve the storage dtype used by a frozen vision encoder.

    BF16/FP16 are useful for CUDA-resident frozen weights.  CPU fallback is
    intentionally kept in FP32 because the depth-to-translation data path is
    also expected to work on machines without BF16 kernels.
    """
    device = torch.device(device)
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
    if device.type != "cuda" and dtype != torch.float32:
        return torch.float32
    return dtype


class FrozenDINOv3Encoder(nn.Module):
    """Frozen local DINOv3 dense patch encoder."""

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device | str,
        *,
        load_weights: bool = True,
        parameter_dtype: str | torch.dtype | None = None,
    ):
        super().__init__()
        try:
            from transformers import DINOv3ViTConfig, DINOv3ViTModel
        except (ImportError, ModuleNotFoundError) as exc:
            raise ImportError("DINOv3 requires a transformers build with DINOv3ViTModel") from exc
        path = Path(model_path).expanduser().resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"DINOv3 checkpoint directory is invalid: {path}")
        if load_weights:
            self.model = DINOv3ViTModel.from_pretrained(path, local_files_only=True)
        else:
            self.model = DINOv3ViTModel(DINOv3ViTConfig.from_pretrained(path, local_files_only=True))
        self.patch_size = int(self.model.config.patch_size)
        self.hidden_dim = int(self.model.config.hidden_size)
        self.num_prefix_tokens = 1 + int(self.model.config.num_register_tokens)
        self.register_buffer("image_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.parameter_dtype = _resolve_parameter_dtype(device, parameter_dtype)
        self.to(device=device, dtype=self.parameter_dtype)
        self.eval()

    def train(self, mode: bool = True) -> "FrozenDINOv3Encoder":
        super().train(False)
        self.model.eval()
        return self

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DINOv3 images must have shape [V,3,H,W]")
        height = (int(images.shape[-2]) // self.patch_size) * self.patch_size
        width = (int(images.shape[-1]) // self.patch_size) * self.patch_size
        if min(height, width) < self.patch_size:
            raise ValueError("DINOv3 input is smaller than one patch")
        images = F.interpolate(images.float(), size=(height, width), mode="bilinear", align_corners=False)
        images = (images - self.image_mean.to(images)) / self.image_std.to(images)
        parameter = next(self.model.parameters())
        output = self.model(pixel_values=images.to(parameter.device, dtype=parameter.dtype), return_dict=True)
        patches = output.last_hidden_state[:, self.num_prefix_tokens:]
        patch_height, patch_width = height // self.patch_size, width // self.patch_size
        if patches.shape[1] != patch_height * patch_width:
            raise RuntimeError("DINOv3 returned an unexpected patch-token count")
        return patches.reshape(images.shape[0], patch_height, patch_width, self.hidden_dim).float()

    @torch.inference_mode()
    def trellis_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Official TRELLIS.2 DINO normalization, retaining CLS/register tokens.

        Crops must already have the intended size. This path deliberately
        bypasses HF's learned final norm, as the official extractor does.
        DTT's patch-only forward and its pretrained centre inputs are unchanged.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DINO images must have shape [V,3,H,W]")
        h, w = images.shape[-2:]
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("TRELLIS crop size must be divisible by DINO patch size")
        images = (images.float() - self.image_mean.to(images)) / self.image_std.to(images)
        parameter = self.model.embeddings.patch_embeddings.weight
        images = images.to(device=parameter.device, dtype=parameter.dtype)
        tokens = self.model.embeddings(images, bool_masked_pos=None)
        positions = self.model.rope_embeddings(images)
        for layer in self.model.layer:
            tokens = layer(tokens, position_embeddings=positions)
        tokens = F.layer_norm(tokens, tokens.shape[-1:]).float()
        prefix = tokens[:, :self.num_prefix_tokens]
        patches = tokens[:, self.num_prefix_tokens:].reshape(
            len(images), h // self.patch_size, w // self.patch_size, self.hidden_dim)
        return patches, prefix


def transform_anchor_points_to_cameras(
    anchors_first: torch.Tensor,
    camera_from_first: torch.Tensor,
) -> torch.Tensor:
    """Transform first-camera points to every DA3 camera frame.

    DA3 returns ``camera_from_first`` as a first-camera -> view transform,
    i.e. ``p_view = R p_first + t``.  Applying the inverse here would mirror
    the cloud and is the common source of a one-view-only failure.
    """
    if anchors_first.ndim not in (2, 3) or anchors_first.shape[-1] != 3:
        raise ValueError("anchors_first must have shape [A,3] or [B,A,3]")
    if camera_from_first.ndim not in (3, 4) or camera_from_first.shape[-2:] != (4, 4):
        raise ValueError("camera_from_first must have shape [V,4,4] or [B,V,4,4]")
    if camera_from_first.ndim == 3:
        points = anchors_first if anchors_first.ndim == 3 else anchors_first[None]
        rotation = camera_from_first[..., :3, :3]
        translation = camera_from_first[..., :3, 3]
        transformed = torch.einsum("vij,baj->bvai", rotation, points) + translation[None, :, None, :]
        return transformed[0] if anchors_first.ndim == 2 else transformed
    if anchors_first.ndim != 3 or anchors_first.shape[0] != camera_from_first.shape[0]:
        raise ValueError("batched cameras require anchors_first with shape [B,A,3]")
    rotation = camera_from_first[..., :3, :3]
    translation = camera_from_first[..., :3, 3]
    return torch.einsum("bvij,baj->bvai", rotation, anchors_first) + translation[:, :, None, :]


def _project_anchors(
    anchors_camera: torch.Tensor,
    intrinsics: torch.Tensor,
    raster_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = (int(v) for v in raster_size)
    if anchors_camera.ndim not in (3, 4):
        raise ValueError("anchors_camera must have shape [V,A,3] or [B,V,A,3]")
    if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError("intrinsics must have shape [V,3,3]")
    k = intrinsics.float()
    # Intrinsics are in DA3 depth pixels.  The caller supplies a K already
    # scaled to the requested raster, so this helper only projects.
    if anchors_camera.ndim == 3:
        fx = k[:, 0, 0].clamp_min(1e-6)[:, None]
        fy = k[:, 1, 1].clamp_min(1e-6)[:, None]
        cx = k[:, 0, 2][:, None]
        cy = k[:, 1, 2][:, None]
    else:
        # The camera set is shared by every object in a chunk.  Insert the
        # object dimension only in the broadcasted scalar camera terms; the
        # returned tensors retain [B,V,A] layout for batched sampling below.
        fx = k[:, 0, 0].clamp_min(1e-6)[None, :, None]
        fy = k[:, 1, 1].clamp_min(1e-6)[None, :, None]
        cx = k[:, 0, 2][None, :, None]
        cy = k[:, 1, 2][None, :, None]
    z = anchors_camera[..., 2]
    u = fx * anchors_camera[..., 0] / z.clamp_min(1e-6) + cx
    v = fy * anchors_camera[..., 1] / z.clamp_min(1e-6) + cy
    uv = torch.stack((u, v), dim=-1)
    valid = torch.isfinite(uv).all(dim=-1) & torch.isfinite(z) & (z > 1e-6)
    valid &= (u >= 0.0) & (u <= float(width - 1)) & (v >= 0.0) & (v <= float(height - 1))
    return uv, valid


@torch.inference_mode()
def extract_anchor_view_features(
    dino: FrozenDINOv3Encoder,
    images: torch.Tensor,
    depth: torch.Tensor,
    camera_from_first: torch.Tensor,
    intrinsics: torch.Tensor,
    anchors_first: torch.Tensor,
    *,
    occlusion_tolerance: float = 0.03,
    patch_maps: torch.Tensor | None = None,
    integer_pixel_centres: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract bicubic DINO features at every anchor in every view.

    Returns ``(features, visible, points_camera, pixels)``.  For one object,
    shapes are ``[A,V,D]``, ``[A,V]``, ``[V,A,3]`` and ``[A,V,2]``.  A batched
    ``anchors_first`` with shape ``[B,A,3]`` returns ``[B,A,V,D]``,
    ``[B,A,V]``, ``[B,V,A,3]`` and ``[B,A,V,2]``.  Bicubic sampling on the
    patch map is the requested cubic-spline interpolation of neighbouring
    patches.  A point is rejected when the depth raster contains a surface
    closer than that point (with a relative tolerance), so occluded views do
    not leak foreground/background appearance into the point descriptor.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [V,3,H,W]")
    if depth.ndim != 3 or depth.shape[0] != images.shape[0]:
        raise ValueError("depth must have shape [V,Hd,Wd]")
    views, _, image_height, image_width = images.shape
    if camera_from_first.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
        raise ValueError("camera and intrinsic view counts must match images")
    if anchors_first.ndim not in (2, 3) or anchors_first.shape[-1] != 3:
        raise ValueError("anchors_first must have shape [A,3] or [B,A,3]")
    batched = anchors_first.ndim == 3
    object_count = int(anchors_first.shape[0]) if batched else 1
    anchors_camera = transform_anchor_points_to_cameras(anchors_first, camera_from_first).float()
    # Project into the depth raster, then map to DINO's resized patch raster.
    k_depth = intrinsics.float()
    uv_depth, project_valid = _project_anchors(anchors_camera, k_depth, tuple(depth.shape[-2:]))
    depth_grid = torch.stack(
        (
            uv_depth[..., 0] / max(depth.shape[-1] - 1, 1) * 2.0 - 1.0,
            uv_depth[..., 1] / max(depth.shape[-2] - 1, 1) * 2.0 - 1.0,
        ),
        dim=-1,
    )
    depth_map = depth.float().unsqueeze(1)
    if batched:
        # grid_sample treats the first dimension as independent images.  The
        # camera/depth raster is shared by all objects, so expand it for the
        # short batched call and reshape the result back to [B,V,A].
        depth_map = (
            depth_map[None]
            .expand(object_count, -1, -1, -1, -1)
            .reshape(object_count * views, 1, depth.shape[-2], depth.shape[-1])
        )
        sampled_depth = sample_depth(
            depth_map, depth_grid.reshape(object_count * views, -1, 1, 2),
        ).squeeze(1).squeeze(-1).reshape(object_count, views, -1)
    else:
        sampled_depth = sample_depth(
            depth_map, depth_grid.unsqueeze(2),
        ).squeeze(1).squeeze(-1)
    z = anchors_camera[..., 2]
    visible = project_valid & (sampled_depth > 1e-6)
    visible &= z <= sampled_depth + torch.maximum(torch.tensor(occlusion_tolerance, device=z.device) * z.abs(), torch.tensor(0.01, device=z.device))

    if patch_maps is None:
        with torch.inference_mode():
            patch_maps = dino(images)
    patch_height, patch_width = patch_maps.shape[1:3]
    processed_height, processed_width = patch_height * dino.patch_size, patch_width * dino.patch_size
    # GT K is expressed in integer pixel-centre coordinates. Convert to
    # image-edge coordinates before resize and patch-centre lookup.
    uv_processed = uv_depth + (0.5 if integer_pixel_centres else 0.0)
    uv_processed[..., 0] *= float(processed_width) / float(depth.shape[-1])
    uv_processed[..., 1] *= float(processed_height) / float(depth.shape[-2])
    # A patch token represents the patch centre.  Subtracting 0.5 maps pixel
    # coordinates to the token lattice before bicubic (cubic B-spline) sample.
    patch_xy = uv_processed / float(dino.patch_size) - 0.5
    patch_grid = torch.stack(
        (
            patch_xy[..., 0] / max(patch_width - 1, 1) * 2.0 - 1.0,
            patch_xy[..., 1] / max(patch_height - 1, 1) * 2.0 - 1.0,
        ), dim=-1,
    )
    maps = patch_maps.permute(0, 3, 1, 2).float()
    if batched:
        maps = (
            maps[None]
            .expand(object_count, -1, -1, -1, -1)
            .reshape(object_count * views, maps.shape[1], patch_height, patch_width)
        )
        sampled = F.grid_sample(
            maps,
            patch_grid.reshape(object_count * views, -1, 1, 2),
            mode="bicubic",
            padding_mode="border",
            align_corners=True,
        ).squeeze(-1).reshape(object_count, views, maps.shape[1], -1)
        # [B,V,D,A] -> [B,A,V,D], and explicitly zero rejected views.
        sampled = sampled.permute(0, 3, 1, 2)
        visible_anchor = visible.transpose(1, 2)
        sampled = torch.where(
            visible_anchor[..., None], sampled, torch.zeros_like(sampled)
        )
        return sampled, visible_anchor, anchors_camera, uv_depth.transpose(1, 2)

    sampled = F.grid_sample(
        maps,
        patch_grid.unsqueeze(2),
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    ).squeeze(-1).permute(0, 2, 1)
    # [V,A,D] -> [A,V,D], and explicitly zero rejected views.
    sampled = torch.where(visible[..., None], sampled, torch.zeros_like(sampled)).permute(1, 0, 2)
    return sampled, visible.transpose(0, 1), anchors_camera, uv_depth.transpose(0, 1)


def aggregate_visible_features(
    view_features: torch.Tensor,
    visible: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-anchor mean/variance while ignoring occluded views."""
    if view_features.ndim not in (3, 4):
        raise ValueError("view_features must be [A,V,D] or [B,A,V,D]")
    expected_visible_shape = view_features.shape[:-1]
    if visible.shape != expected_visible_shape:
        raise ValueError(
            "visible must match view_features without its feature dimension"
        )
    weights = visible.to(view_features.dtype)[..., None]
    # The view axis is immediately before the feature dimension for both the
    # legacy [A,V,D] and batched [B,A,V,D] contracts.  Keeping the reduction
    # in the original dtype/order preserves the same mean/variance definition
    # while allowing the caller to aggregate a chunk on GPU before transfer.
    view_axis = view_features.ndim - 2
    count = weights.sum(dim=view_axis).clamp_min(1.0)
    mean = (view_features * weights).sum(dim=view_axis) / count
    variance = (
        (view_features - mean.unsqueeze(view_axis)).square() * weights
    ).sum(dim=view_axis) / count
    return mean, variance, count.squeeze(-1)


class PointFeatureAggregator(nn.Module):
    """MLPfeat/MLPweight and softmax weighted point feature pooling."""

    def __init__(self, feature_dim: int = 1024, hidden_dim: int | None = None):
        super().__init__()
        feature_dim = int(feature_dim)
        hidden_dim = int(hidden_dim or feature_dim)
        input_dim = feature_dim * 3
        self.feature_mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, feature_dim))
        self.weight_mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    @property
    def mlp_feat(self) -> nn.Module:
        return self.feature_mlp

    @property
    def mlp_weight(self) -> nn.Module:
        return self.weight_mlp

    def forward(self, view_features: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if view_features.ndim != 4 or visible.shape != view_features.shape[:3]:
            raise ValueError("view_features must be [B,A,V,D] and visible [B,A,V]")
        weights = visible.to(view_features.dtype)[..., None]
        count = weights.sum(dim=2).clamp_min(1.0)
        mean = (view_features * weights).sum(dim=2) / count
        variance = ((view_features - mean[:, :, None]).square() * weights).sum(dim=2) / count
        stats = torch.cat((view_features, mean[:, :, None].expand_as(view_features), variance[:, :, None].expand_as(view_features)), dim=-1)
        transformed = self.feature_mlp(stats)
        logits = self.weight_mlp(stats).squeeze(-1).masked_fill(~visible, -torch.inf)
        alpha = torch.softmax(logits, dim=2)
        alpha = torch.where(visible, alpha, torch.zeros_like(alpha))
        pooled = mean + (alpha[..., None] * transformed).sum(dim=2)
        no_view = visible.sum(dim=2) == 0
        pooled = torch.where(no_view[..., None], mean, pooled)
        return pooled, mean, variance


__all__ = [
    "FrozenDINOv3Encoder",
    "PointFeatureAggregator",
    "aggregate_visible_features",
    "extract_anchor_view_features",
    "transform_anchor_points_to_cameras",
]
