"""Periodic visual evaluation and coordinate-rich metadata export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .conditioning import (
    build_grid_evidence,
    object_occupancies,
    geometry_state_masks,
    object_visual_evidence,
)
from multi_view_trellisv2_common.geometry_contract import CLEAN_GT_GEOMETRY_SOURCES, geometry_view_index

from .geometry import da3_first_to_world, transform_points
from .model import _combine_conditions
from .trellis import euler_sample
from .views import (
    SceneFrameSource,
    compile_camera_transforms,
    compile_intrinsics,
    overlay_mask,
)


def occupancy_to_points(
    decoded: torch.Tensor,
    *,
    threshold: float = 0.0,
    bound: float = 0.5,
) -> torch.Tensor:
    """Convert a decoder occupancy/logit volume to voxel-centre points."""

    value = decoded.detach()
    if value.ndim == 5:
        value = value[0, 0]
    elif value.ndim == 4:
        value = value[0]
    if value.ndim != 3:
        raise ValueError(f"decoded occupancy must be [B,1,R,R,R], got {tuple(decoded.shape)}")
    # The official decoder emits logits.  Test doubles often emit probabilities
    # in [0,1], for which 0.5 is the natural threshold.
    effective = 0.5 if float(value.min()) >= 0.0 and float(value.max()) <= 1.0 else float(threshold)
    indices = torch.nonzero(value >= effective, as_tuple=False)
    if indices.numel() == 0:
        return value.new_zeros((0, 3), dtype=torch.float32)
    size = int(value.shape[0])
    return ((indices.float() + 0.5) / float(size) * (2.0 * float(bound)) - float(bound)).float()


def write_ply(path: str | Path, points: Any, *, color: Sequence[int] | None = None) -> None:
    """Write a dependency-free ASCII point cloud."""

    array = points.detach().cpu().numpy() if torch.is_tensor(points) else np.asarray(points)
    array = np.asarray(array, dtype=np.float32).reshape(-1, 3)
    rgb = None if color is None else tuple(int(max(0, min(255, value))) for value in color)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(array)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for row in array:
            if rgb is None:
                handle.write(f"{row[0]:.7g} {row[1]:.7g} {row[2]:.7g}\n")
            else:
                handle.write(f"{row[0]:.7g} {row[1]:.7g} {row[2]:.7g} {rgb[0]} {rgb[1]} {rgb[2]}\n")


def _project_world_points(
    points_world: np.ndarray,
    frame: Mapping[str, Any],
    subset: str,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points with the formal OpenCV camera."""

    from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv

    camera_from_world = np.linalg.inv(camera_to_world_opencv(frame["camera"], subset))
    points_camera = transform_points(points_world, camera_from_world)
    points_camera = np.asarray(points_camera, dtype=np.float64)
    k = compile_intrinsics([frame], image_shape)[0]
    valid = np.isfinite(points_camera).all(axis=-1) & (points_camera[:, 2] > 1e-6)
    if not valid.any():
        return np.empty((0, 2), dtype=np.int32), points_camera
    projected = points_camera[valid] @ k.T
    projected = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
    pixels = np.rint(projected).astype(np.int32)
    h, w = image_shape
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    return pixels[inside], points_camera[valid][inside]


def _point_mask(pixels: np.ndarray, shape: tuple[int, int], radius: int = 1) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if pixels.size == 0:
        return mask
    h, w = shape
    for x, y in pixels:
        x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
        mask[y0:y1, x0:x1] = True
    return mask


def _largest_frame_position(sample: Any, obj: Any, view_index: int | None) -> int:
    masks = sample.dtt_sample.metadata.get("selected_masks")
    frame_pos = 0 if view_index is None else int(view_index)
    if masks is not None:
        mask_array = np.asarray(masks)
        frame_pos = int(np.clip(frame_pos, 0, max(len(mask_array) - 1, 0)))
        chosen = geometry_view_index(mask_array, int(obj.mask_id))
        if chosen is not None:
            frame_pos = chosen
    return frame_pos


def _world_from_da3(
    sample: Any,
    points_da3: Any,
    rho: float,
    *,
    frame_pos: int = 0,
) -> np.ndarray:
    """Invert the exact selected-view DA3/GT rebase when metadata is present."""

    value = torch.as_tensor(points_da3, dtype=torch.float32)
    metadata = getattr(sample.dtt_sample, "metadata", {}) or {}
    da3_cameras = metadata.get("da3_camera_from_first")
    da3_intrinsics = metadata.get("da3_intrinsics")
    if metadata.get("geometry_source") in CLEAN_GT_GEOMETRY_SOURCES:
        if not np.isclose(float(rho), 1.0):
            raise ValueError("clean GT frame must retain unit scale")
        world = transform_points(value, sample.world_from_first)
    elif da3_cameras is None and da3_intrinsics is None:
        # Only genuinely legacy scalar-gauge samples use this path. Invalid
        # or incomplete camera metadata must not silently change geometry.
        world = transform_points(value / max(float(rho), 1e-8), sample.world_from_first)
    else:
        if da3_cameras is None or da3_intrinsics is None:
            raise ValueError("incomplete DA3 camera metadata for world export")
        gt_cameras = sample.metadata.get("gt_camera_from_first")
        gt_intrinsics = sample.metadata.get("gt_intrinsics")
        if gt_cameras is None:
            source_subset = str(getattr(sample, "scene", {}).get("subset") or sample.subset)
            gt_cameras = compile_camera_transforms(sample.frames, source_subset)[2]
        if gt_intrinsics is None:
            depth = metadata["da3_depth"]
            depth_shape = tuple(int(v) for v in torch.as_tensor(depth).shape[-2:])
            gt_intrinsics = compile_intrinsics(sample.frames, depth_shape)
        world = da3_first_to_world(
            value, sample.world_from_first, rho=rho,
            gt_camera_from_first=gt_cameras, gt_intrinsics=gt_intrinsics,
            da3_camera_from_first=da3_cameras, da3_intrinsics=da3_intrinsics,
            view_index=int(frame_pos),
        )
    return np.asarray(world.detach().cpu() if torch.is_tensor(world) else world, dtype=np.float64)


def _center_world(
    sample: Any,
    center_da3: torch.Tensor | None,
    rho: float,
    *,
    frame_pos: int = 0,
) -> np.ndarray | None:
    if center_da3 is None:
        return None
    return _world_from_da3(sample, torch.as_tensor(center_da3).reshape(1, 3), rho, frame_pos=frame_pos)[0]


def save_object_evaluation(
    sample: Any,
    obj: Any,
    generated_local: torch.Tensor,
    output_dir: str | Path,
    *,
    generated_center_local: torch.Tensor | None = None,
    step: int = 0,
    view_index: int | None = None,
) -> dict[str, Any]:
    """Save one object's clouds, mask overlay, comparison image and metadata."""

    root = Path(output_dir) / str(sample.scene_id) / f"object_{int(obj.mask_id):05d}"
    root.mkdir(parents=True, exist_ok=True)
    generated = torch.as_tensor(generated_local, dtype=torch.float32).reshape(-1, 3).cpu()
    # Re-centre/rescale the generated result in its own local cube.  Besides
    # the marker below, retaining this tensor makes the requested diagnostic
    # transform directly inspectable in the NPZ/PLY outputs.
    if len(generated):
        g_lower = generated.min(dim=0).values
        g_upper = generated.max(dim=0).values
        g_center_local = (
            torch.as_tensor(generated_center_local, dtype=torch.float32).reshape(3)
            if generated_center_local is not None
            else (g_lower + g_upper) * 0.5
        )
        g_scale = (generated - g_center_local).abs().amax().clamp_min(1e-6) / 0.5
        generated_recentered_local = (generated - g_center_local) / g_scale
    else:
        g_center_local = torch.zeros(3)
        g_scale = torch.tensor(1.0)
        generated_recentered_local = generated.clone()
    merged = torch.cat((obj.partial_local.cpu(), obj.full_local.cpu()), dim=0)
    labels = np.concatenate(
        (np.zeros((len(obj.partial_local),), dtype=np.int8), np.ones((len(obj.full_local),), dtype=np.int8))
    )
    np.savez_compressed(
        root / "partial_full_merged_local.npz",
        points=merged.numpy(),
        source_label=labels,
        partial_local=obj.partial_local.cpu().numpy(),
        full_local=obj.full_local.cpu().numpy(),
        generated_local=generated.numpy(),
        generated_recentered_local=generated_recentered_local.numpy(),
    )
    write_ply(root / "partial_full_merged_local.ply", merged)
    write_ply(root / "generated_local.ply", generated, color=(40, 150, 255))
    target_coords = getattr(obj, "full_voxel_coords", None)
    if target_coords is not None:
        target_local = (
            (target_coords.cpu().float() + 0.5) / int(obj.full_voxel_resolution)
            * (2 * float(obj.full_voxel_bound)) - float(obj.full_voxel_bound)
        )
        write_ply(root / "target_voxels_local.ply", target_local, color=(80, 200, 100))

    rho = float(getattr(obj, "rho_s", 1.0))
    frame_pos = _largest_frame_position(sample, obj, view_index)
    pred_center = torch.as_tensor(obj.predicted_center_da3, dtype=torch.float32)
    generated_da3 = generated * float(obj.partial_scale) + pred_center
    generated_world = _world_from_da3(sample, generated_da3, rho, frame_pos=frame_pos)
    pred_world = _center_world(sample, pred_center, rho, frame_pos=frame_pos)
    true_world = _center_world(sample, getattr(obj, "true_center_da3", None), rho, frame_pos=frame_pos)

    generated_center_da3 = pred_center + g_center_local * float(obj.partial_scale)
    write_ply(
        root / "generated_recentered_local.ply",
        generated_recentered_local,
        color=(180, 80, 255),
    )
    generated_center_world = _center_world(sample, generated_center_da3, rho, frame_pos=frame_pos)

    frames = sample.frames
    frame = frames[frame_pos]
    source = SceneFrameSource(sample.scene.get("_dtt_root", "."))
    rgb = source.load_rgb(frame)
    gt_mask = source.load_instance_id(frame) == int(obj.mask_id)
    source_subset = str(sample.scene.get("subset") or sample.subset)
    pixels, _ = _project_world_points(
        np.asarray(generated_world), frame, source_subset, tuple(rgb.shape[:2])
    )
    generated_mask = _point_mask(pixels, tuple(rgb.shape[:2]), radius=1)
    # Red = true instance mask; blue = generated point projection.
    overlay = overlay_mask(rgb, gt_mask, color=(255, 64, 32), alpha=0.42)
    overlay = overlay_mask(overlay, generated_mask, color=(32, 128, 255), alpha=0.55)
    try:
        from PIL import Image, ImageDraw

        image = Image.fromarray(overlay)
        draw = ImageDraw.Draw(image)
        h, w = overlay.shape[:2]

        def draw_center(world: np.ndarray | None, color: tuple[int, int, int], label: str) -> None:
            if world is None:
                return
            point_pixels, _ = _project_world_points(world.reshape(1, 3), frame, source_subset, (h, w))
            if len(point_pixels):
                x, y = map(int, point_pixels[0])
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, width=2)
                draw.text((x + 6, y - 6), label, fill=color)

        draw_center(pred_world, (255, 255, 0), "pred")
        draw_center(true_world, (0, 255, 0), "gt")
        draw_center(generated_center_world, (255, 0, 255), "gen")
        image.save(root / "rgb_gt_generated_overlay.png")
        # A compact side-by-side comparison is easier to inspect in batches.
        gt_image = Image.fromarray(overlay_mask(rgb, gt_mask, color=(255, 64, 32), alpha=0.55))
        gen_image = Image.fromarray(overlay_mask(rgb, generated_mask, color=(32, 128, 255), alpha=0.55))
        comparison = Image.new("RGB", (w * 2, h))
        comparison.paste(gt_image, (0, 0))
        comparison.paste(gen_image, (w, 0))
        comparison.save(root / "gt_vs_generated.png")
    except (ImportError, OSError):
        np.save(root / "rgb_gt_generated_overlay.npy", overlay)

    metadata = {
        "step": int(step),
        "subset": sample.subset,
        "data_source": sample.metadata.get("data_source", sample.subset),
        "source_view_index": sample.metadata.get("source_view_index", -1),
        "front3d_probability": sample.metadata.get("front3d_probability", 0.0),
        "sampling_purpose": sample.metadata.get("sampling_purpose", "evaluation"),
        "geometry_rebase": getattr(obj, "geometry_rebase", "legacy_unspecified"),
        "world_inverse_view_position": int(frame_pos),
        "true_center_source": getattr(obj, "true_center_source", "legacy_unspecified"),
        "geometry_source": sample.dtt_sample.metadata.get("geometry_source", "da3"),
        "geometry_noise": sample.dtt_sample.metadata.get("geometry_noise"),
        "depth_calibration": sample.dtt_sample.metadata.get("depth_calibration"),
        "distance_unit": sample.dtt_sample.metadata.get("distance_unit", "meter"),
        "world_inverse_mode": ("clean_gt_first_camera" if
            sample.dtt_sample.metadata.get("geometry_source") in CLEAN_GT_GEOMETRY_SOURCES else "selected_view_affine" if
            sample.dtt_sample.metadata.get("da3_camera_from_first") is not None else "scalar_rho"),
        "scene_id": sample.scene_id,
        "object_id": str(obj.object_id),
        "mask_id": int(obj.mask_id),
        "category": obj.category,
        "selected_view_indices": [int(v) for v in sample.view_indices],
        "largest_mask_view_position": int(frame_pos),
        "largest_mask_view_index": int(sample.view_indices[frame_pos]),
        "rho_s_da3_over_gt": rho,
        "predicted_center_da3_first": pred_center.tolist(),
        "true_center_da3_first": None if getattr(obj, "true_center_da3", None) is None else torch.as_tensor(obj.true_center_da3).tolist(),
        "generated_center_da3_first": generated_center_da3.tolist(),
        "predicted_center_world": None if pred_world is None else pred_world.tolist(),
        "true_center_world": None if true_world is None else true_world.tolist(),
        "generated_center_world": None if generated_center_world is None else generated_center_world.tolist(),
        "partial_local_scale_da3": float(obj.partial_scale),
        "generated_local_recenter": g_center_local.tolist(),
        "generated_local_rescale": float(g_scale),
        "generated_recentered_local_bounds": [
            float(generated_recentered_local.min()) if len(generated_recentered_local) else 0.0,
            float(generated_recentered_local.max()) if len(generated_recentered_local) else 0.0,
        ],
        "partial_point_count": int(len(obj.partial_local)),
        "full_point_count_after_clip": int(len(obj.full_local)),
        "generated_point_count": int(len(generated)),
        "coordinate_contract": sample.metadata.get("coordinate_contract"),
        "first_from_world": np.asarray(sample.first_from_world).tolist(),
        "world_from_first": np.asarray(sample.world_from_first).tolist(),
        "generated_projection_point_count": int(len(pixels)),
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


@torch.no_grad()
def evaluate_scene(
    model: Any,
    sample: Any,
    output_dir: str | Path,
    *,
    device: torch.device | str,
    steps: int = 50,
    max_objects: int | None = None,
    step: int = 0,
) -> list[dict[str, Any]]:
    """Run complete denoising for one randomly-viewed scene and save outputs."""

    model_module = model.module if hasattr(model, "module") else model
    model_module.eval()
    records: list[dict[str, Any]] = []
    for obj in sample.objects[: max_objects or len(sample.objects)]:
        full_occ, partial_occ = object_occupancies(
            obj,
            resolution=int(model_module.config.data.voxel_resolution),
            bound=0.5,
            device=device,
        )
        del full_occ  # The evaluation path needs only the partial source.
        grids, visible = build_grid_evidence(
            obj,
            grid_size=int(model_module.config.model.grid_size),
            feature_dim=int(model_module.config.model.dino_feature_dim),
            device=device,
        )
        partial_latent = model_module.encode(partial_occ)
        support, free, confidence = geometry_state_masks(
            partial_occ, getattr(obj, "known_free", None),
            latent_resolution=int(partial_latent.shape[-1]),
        )
        support, free, confidence = (
            value.to(dtype=partial_latent.dtype) for value in (support, free, confidence)
        )
        from .trellis import compose_source

        initial = compose_source(
            partial_latent,
            confidence,
            rho=float(model_module.config.model.source_partial_weight),
        )
        # FP32 optimizer weights still use the configured mixed precision
        # for conditioning and denoising, just as in the training forward.
        precision = str(model_module.config.train.precision)
        with torch.autocast(
            device_type=torch.device(device).type,
            dtype=torch.float16 if precision == "fp16" else torch.bfloat16,
            enabled=torch.device(device).type == "cuda" and precision in {"fp16", "bf16"},
        ):
            grid_result = model_module.aggregate_grid(grids, visible)
            grid = grid_result.features[None] if grid_result.features.ndim == 2 else grid_result.features
            spatial_condition, spatial_mask = model_module.spatial_condition(
                grid,
                grid_visible=grid_result.visible,
                support=support,
                known_free=free,
            )
            visual_features, visual_cameras = object_visual_evidence(obj, device=device)
            visual_condition, visual_mask = model_module.visual_condition(
                visual_features,
                visual_cameras,
                batch_size=int(partial_latent.shape[0]),
            )
            visual_attention_bias = model_module.visual_attention_bias(
                visual_features,
                visual_cameras,
                batch_size=int(partial_latent.shape[0]),
            )
            combined_condition, _, combined_attention_bias = _combine_conditions(
                spatial_condition,
                spatial_mask,
                visual_condition,
                visual_mask,
                visual_attention_bias,
            )
            generated_latent = euler_sample(
                model_module.flow,
                initial,
                combined_condition,
                steps=int(steps),
                sigma_min=float(model_module.config.model.flow_sigma_min),
                model_kwargs={"attention_bias": combined_attention_bias,
                              "spatial_token_counts": spatial_mask.sum(dim=1)},
            )
        decoded = model_module.decode(generated_latent)
        generated_local = occupancy_to_points(decoded)
        records.append(
            save_object_evaluation(
                sample,
                obj,
                generated_local,
                output_dir,
                step=step,
            )
        )
    return records


__all__ = [
    "evaluate_scene",
    "occupancy_to_points",
    "save_object_evaluation",
    "write_ply",
]
