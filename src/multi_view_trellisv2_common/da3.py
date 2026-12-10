"""Frozen DA3 depth and camera inference shared by training and diagnostics."""
from __future__ import annotations

import copy
from functools import partial
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .raster_geometry import resize_depth, resize_intrinsics


DA3_PATCH_SIZE = 14


def _umeyama_sim3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve ``dst_pts ~= scale * (src_pts @ rot.T) + trans`` via closed-form SVD."""
    mu_s = src_pts.mean(axis=0)
    mu_d = dst_pts.mean(axis=0)
    cs = src_pts - mu_s
    cd = dst_pts - mu_d
    cov = (cd.T @ cs) / len(src_pts)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rot = u @ sign @ vt
    var_s = float((cs ** 2).sum() / len(src_pts))
    scale = float(np.trace(np.diag(d) @ sign) / max(var_s, 1e-12))
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _camera_centers(ext_w2c: np.ndarray) -> np.ndarray:
    ext = np.asarray(ext_w2c, dtype=np.float64)
    if ext.shape[-2:] == (3, 4):
        padded = np.repeat(np.eye(4, dtype=np.float64)[None], len(ext), axis=0)
        padded[:, :3, :4] = ext
        ext = padded
    return np.linalg.inv(ext)[:, :3, 3]


def _has_valid_camera_baseline(ext_w2c: np.ndarray, min_baseline: float = 0.05) -> bool:
    if len(ext_w2c) < 2:
        return False
    centers = _camera_centers(ext_w2c)
    if not np.isfinite(centers).all():
        return False
    i, j = np.triu_indices(len(centers), k=1)
    dists = np.linalg.norm(centers[i] - centers[j], axis=1)
    return bool(np.any(dists > min_baseline))


def align_pose_scale(
    ext_est: np.ndarray,
    ext_gt: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[float, dict[str, object]]:
    """Recover metric depth scale strictly from predicted vs supplied camera centres."""
    c_est = _camera_centers(ext_est)
    c_gt = _camera_centers(ext_gt)
    if len(c_gt) < 2 or len(c_est) != len(c_gt):
        raise ValueError("Pose scale alignment requires matching multi-view cameras (V >= 2)")
    if not (np.isfinite(c_est).all() and np.isfinite(c_gt).all()):
        raise ValueError("Pose scale alignment received non-finite camera centres")

    i, j = np.triu_indices(len(c_gt), k=1)
    d_gt = np.linalg.norm(c_gt[i] - c_gt[j], axis=1)
    d_est = np.linalg.norm(c_est[i] - c_est[j], axis=1)
    valid_pairs = (d_est > 1e-4) & (d_gt > 0.05)
    if not np.any(valid_pairs):
        raise ValueError("Supplied or predicted cameras have no non-degenerate metric baseline")
    pair_scale = float(np.median(d_gt[valid_pairs] / d_est[valid_pairs]))

    if len(c_gt) < 4:
        return pair_scale, {
            "method": "pairwise_camera_baseline_median",
            "scale": pair_scale,
            "pose_center_error_median_m": 0.0,
        }

    s0, r0, t0 = _umeyama_sim3(c_est, c_gt)
    errs0 = np.linalg.norm(s0 * (c_est @ r0.T) + t0 - c_gt, axis=1)
    if len(c_gt) < 6 or not np.isfinite(s0) or s0 <= 0:
        scale = float(s0) if (np.isfinite(s0) and s0 > 0) else pair_scale
        return scale, {
            "method": "umeyama_sim3",
            "scale": scale,
            "pose_center_error_median_m": float(np.median(errs0)),
            "pose_center_error_max_m": float(np.max(errs0)),
        }

    rng = np.random.default_rng(seed)
    thresh = max(0.03, 0.05 * float(np.median(d_gt[valid_pairs])))
    best_inliers = errs0 <= thresh
    best = (
        int(best_inliers.sum()),
        float(errs0[best_inliers].mean()) if np.any(best_inliers) else np.inf,
        s0,
        r0,
        t0,
        best_inliers,
    )
    for _ in range(128):
        idx = rng.choice(len(c_gt), size=3, replace=False)
        s, r, t = _umeyama_sim3(c_est[idx], c_gt[idx])
        if not np.isfinite(s) or s <= 0:
            continue
        errs = np.linalg.norm(s * (c_est @ r.T) + t - c_gt, axis=1)
        inl = errs <= thresh
        k = int(inl.sum())
        mean_err = float(errs[inl].mean()) if k > 0 else np.inf
        if (k > best[0]) or (k == best[0] and mean_err < best[1]):
            best = (k, mean_err, s, r, t, inl)
    s_best, r_best, t_best = best[2:5]
    errs_best = np.linalg.norm(s_best * (c_est @ r_best.T) + t_best - c_gt, axis=1)
    fine_thresh = max(0.02, min(thresh, float(np.median(errs_best)) * 2.5))
    inl = errs_best <= fine_thresh
    if int(inl.sum()) < 3:
        inl = best[5]
    s, r, t = _umeyama_sim3(c_est[inl], c_gt[inl]) if int(inl.sum()) >= 3 else (s_best, r_best, t_best)
    if not np.isfinite(s) or s <= 0:
        s = pair_scale
    errs = np.linalg.norm(s * (c_est @ r.T) + t - c_gt, axis=1)
    return float(s), {
        "method": "ransac_umeyama_sim3",
        "scale": float(s),
        "pairwise_scale": pair_scale,
        "inliers": int(inl.sum()),
        "pose_center_error_median_m": float(np.median(errs)),
        "pose_center_error_max_m": float(np.max(errs)),
    }


def bilateral_conf_upsample(
    depth_lr: torch.Tensor,
    conf_lr: torch.Tensor,
    rgb_hr: torch.Tensor,
    *,
    radius: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Edge-preserving RGB + confidence guided depth upsampling to prevent silhouette bleeding."""
    if rgb_hr.ndim != 4 or rgb_hr.shape[1] != 3:
        raise ValueError("rgb_hr must have shape [V,3,H,W]")
    views, _, height, width = rgb_hr.shape
    device = depth_lr.device
    rgb_hr = rgb_hr.to(device=device, dtype=torch.float32)
    conf_lr = conf_lr.to(device=device, dtype=torch.float32)
    d_bi = resize_depth(depth_lr.float(), (height, width))
    c_bi = F.interpolate(
        conf_lr[:, None], size=(height, width), mode="bilinear", align_corners=False
    )[:, 0]

    ksize = 2 * int(radius) + 1
    d_max = F.max_pool2d(d_bi[:, None], ksize, stride=1, padding=radius)[:, 0]
    d_min = -F.max_pool2d(-d_bi[:, None], ksize, stride=1, padding=radius)[:, 0]
    is_edge = ((d_max - d_min) / d_bi.clamp_min(0.05)) > 0.04

    d_nn = F.interpolate(depth_lr[:, None].float(), size=(height, width), mode="nearest-exact")
    c_nn = F.interpolate(conf_lr[:, None], size=(height, width), mode="nearest-exact")

    d_patches = F.unfold(d_nn, kernel_size=ksize, padding=radius).reshape(
        views, ksize * ksize, height, width
    )
    c_patches = F.unfold(c_nn, kernel_size=ksize, padding=radius).reshape(
        views, ksize * ksize, height, width
    )
    rgb_patches = F.unfold(rgb_hr, kernel_size=ksize, padding=radius).reshape(
        views, 3, ksize * ksize, height, width
    )

    color_diff2 = ((rgb_patches - rgb_hr[:, :, None]) ** 2).sum(dim=1)
    c_norm = c_patches / c_patches.amax(dim=1, keepdim=True).clamp_min(1e-6)
    valid_patch = torch.isfinite(d_patches) & (d_patches > 0)
    logits = -color_diff2 / (2.0 * (0.035 ** 2)) + 4.0 * torch.log(c_norm.clamp_min(1e-4))
    logits = logits.masked_fill(~valid_patch, -1e9)
    best_idx = logits.argmax(dim=1, keepdim=True)
    d_sharp = torch.gather(d_patches, 1, best_idx)[:, 0]
    c_sharp = torch.gather(c_patches, 1, best_idx)[:, 0]
    use_sharp = is_edge & valid_patch.any(dim=1)
    return torch.where(use_sharp, d_sharp, d_bi), torch.where(use_sharp, c_sharp, c_bi)


def clean_pointcloud_depth(
    depth: np.ndarray,
    conf: np.ndarray | None,
    camera_from_first: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Suppress silhouette flying pixels and multi-view free-space violations (no GT depth/masks).

    ``camera_from_first`` is ``[V,4,4]`` OpenCV world-to-camera in the first-camera
    gauge and ``intrinsics`` is ``[V,3,3]`` in integer pixel centres matching ``depth``.
    """
    views, height, width = depth.shape
    if views < 2:
        return depth.copy()
    w2c = np.asarray(camera_from_first, dtype=np.float64)
    c2w = np.linalg.inv(w2c)
    ks = np.asarray(intrinsics, dtype=np.float64)
    conf_arr = (
        np.ones_like(depth, dtype=np.float32)
        if conf is None
        else np.asarray(conf, dtype=np.float32)
    )

    clean = np.asarray(depth, dtype=np.float32).copy()
    dt = torch.from_numpy(clean)[:, None].float()
    dmax = F.max_pool2d(dt, 3, stride=1, padding=1)[:, 0].numpy()
    dmin = -F.max_pool2d(-dt, 3, stride=1, padding=1)[:, 0].numpy()
    rel_jump = (dmax - dmin) / np.maximum(clean, 0.05)

    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    free_violations = np.zeros((views, height, width), dtype=np.int32)
    confirmations = np.zeros((views, height, width), dtype=np.int32)

    for i in range(views):
        zi = clean[i]
        if not np.any(zi > 0.05):
            continue
        ray_c = np.stack(
            [(xx - ks[i, 0, 2]) / ks[i, 0, 0], (yy - ks[i, 1, 2]) / ks[i, 1, 1], np.ones_like(zi)],
            axis=-1,
        )
        pts_cam_i = (ray_c * zi[..., None]).reshape(-1, 3)
        for j in range(views):
            if i == j:
                continue
            rel_ji = w2c[j] @ c2w[i]
            p_j = pts_cam_i @ rel_ji[:3, :3].T + rel_ji[:3, 3]
            zj_proj = p_j[:, 2]
            pos = zj_proj > 0.08
            u = np.full(len(zj_proj), -1, dtype=np.int32)
            v = np.full(len(zj_proj), -1, dtype=np.int32)
            u[pos] = np.rint(p_j[pos, 0] * ks[j, 0, 0] / zj_proj[pos] + ks[j, 0, 2]).astype(np.int32)
            v[pos] = np.rint(p_j[pos, 1] * ks[j, 1, 1] / zj_proj[pos] + ks[j, 1, 2]).astype(np.int32)
            ins = pos & (u >= 1) & (u < width - 1) & (v >= 1) & (v < height - 1)
            idx = np.flatnonzero(ins)
            if len(idx) == 0:
                continue
            zj_min = dmin[j, v[idx], u[idx]]
            zj_max = dmax[j, v[idx], u[idx]]
            zp = zj_proj[idx]
            tol = 0.035 + 0.02 * zp
            viol = (zj_min > 0.05) & (zp + tol < zj_min)
            conf_hit = (zj_min > 0.05) & (zp >= zj_min - tol) & (zp <= zj_max + tol)
            free_violations.reshape(views, -1)[i, idx[viol]] += 1
            confirmations.reshape(views, -1)[i, idx[conf_hit]] += 1

    for i in range(views):
        c_q20 = float(np.quantile(conf_arr[i], 0.20))
        bad = (
            ((rel_jump[i] > 0.06) & ((conf_arr[i] < c_q20) | (free_violations[i] >= 1)))
            | ((free_violations[i] >= 2) & (confirmations[i] < free_violations[i]))
        )
        clean[i][bad] = 0.0
    return clean


def _erode_mask_4conn(mask: np.ndarray) -> np.ndarray:
    eroded = np.zeros_like(mask, dtype=bool)
    if mask.shape[0] > 2 and mask.shape[1] > 2:
        eroded[1:-1, 1:-1] = (
            mask[1:-1, 1:-1]
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
    return eroded


def refine_mask_edges_on_depth(
    pc_depth: np.ndarray,
    masks: np.ndarray,
    *,
    dense_depth: np.ndarray | None = None,
    depth_conf: np.ndarray | None = None,
    min_object_points: int = 1350,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress 1px silhouette jump artifacts while preserving support on small objects."""
    clean_depth = np.asarray(pc_depth, dtype=np.float32).copy()
    clean_masks = np.asarray(masks).copy()
    ref_depth = clean_depth if dense_depth is None else np.asarray(dense_depth, dtype=np.float32)
    dt = torch.from_numpy(ref_depth)[:, None].float()
    dmax = F.max_pool2d(dt, 3, stride=1, padding=1)[:, 0].numpy()
    dmin = -F.max_pool2d(-dt, 3, stride=1, padding=1)[:, 0].numpy()
    rel_jump = (dmax - dmin) / np.maximum(ref_depth, 0.05)

    all_ids = [int(x) for x in np.unique(clean_masks) if int(x) > 0]
    for oid in all_ids:
        areas = [int(np.count_nonzero(clean_masks[v] == oid)) for v in range(len(clean_masks))]
        total_raw_area = sum(areas)
        max_area = max(areas, default=0)
        min_keep_area = (
            max(32, int(0.02 * max_area)) if (max_area >= 200 and total_raw_area >= 2000) else 1
        )
        for v in range(len(clean_masks)):
            m = clean_masks[v] == oid
            area = areas[v]
            if 0 < area < min_keep_area:
                clean_masks[v][m] = 0
                continue
            if area >= 25:
                er = _erode_mask_4conn(m)
                if np.count_nonzero(er) >= 10:
                    edge = m & (~er)
                    bad_edge = edge & (rel_jump[v] > 0.045)
                    if np.count_nonzero(m & (clean_depth[v] > 0) & (~bad_edge)) >= max(
                        16, int(0.4 * area)
                    ):
                        clean_depth[v][bad_edge] = 0.0

        obj_mask = clean_masks == oid
        valid_count = int(np.count_nonzero(obj_mask & (clean_depth > 0.05)))
        avail_mask = obj_mask & (ref_depth > 0.05)
        avail_count = int(np.count_nonzero(avail_mask))
        target_min = min(avail_count, int(min_object_points))
        if valid_count < target_min and dense_depth is not None:
            missing_mask = avail_mask & ~(clean_depth > 0.05)
            need = target_min - valid_count
            if depth_conf is not None and int(np.count_nonzero(missing_mask)) > need:
                scores = np.asarray(depth_conf)[missing_mask] - 2.0 * rel_jump[missing_mask]
                thresh = np.partition(scores, -need)[-need]
                restore = np.zeros_like(missing_mask)
                restore[missing_mask] = scores >= thresh
                clean_depth[restore] = ref_depth[restore]
            else:
                clean_depth[missing_mask] = ref_depth[missing_mask]
    return clean_depth, clean_masks


def resize_da3_images(
    images: torch.Tensor,
    *,
    image_size: int | None = None,
    patch_size: int = DA3_PATCH_SIZE,
) -> torch.Tensor:
    """Resize once to the nearest DA3 patch grid; native resolution by default.

    Training may explicitly request a longest-edge size to control memory.
    Both modes use the same interpolation and integer pixel-centre mapping.
    """

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("DA3 images must have shape [V,3,H,W]")
    patch_size = int(patch_size)
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    height, width = (int(images.shape[-2]), int(images.shape[-1]))
    if image_size is not None and (not isinstance(image_size, int) or image_size < patch_size):
        raise ValueError("image_size must be at least one patch, or None for native resolution")
    scale = 1.0 if image_size is None else float(image_size) / max(height, width)
    resized_size = (
        max(patch_size, int(height * scale / patch_size + 0.5) * patch_size),
        max(patch_size, int(width * scale / patch_size + 0.5) * patch_size),
    )
    if min(height, width) < patch_size:
        raise ValueError(
            "DA3 images must be at least one patch in each dimension; "
            f"got {(height, width)} with patch_size={patch_size}"
        )
    if resized_size == (height, width):
        return images
    return F.interpolate(
        images.float(),
        size=resized_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )



def _resolve_frozen_parameter_dtype(
    device: torch.device,
    requested: str | torch.dtype | None,
) -> torch.dtype:
    """Use reduced precision for CUDA-resident frozen DA3 weights only."""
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



def _cast_feature_args_to_fp32(module: nn.Module, args: tuple[object, ...]) -> tuple[object, ...]:
    """Cast DA3 head feature lists to the FP32 head's input contract."""
    del module
    if not args:
        return args
    features = args[0]
    if isinstance(features, (list, tuple)):
        converted = tuple(
            value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
            for value in features
        )
        return (converted, *args[1:])
    if isinstance(features, torch.Tensor) and features.is_floating_point():
        return (features.float(), *args[1:])
    return args


def _resolve_da3_checkpoint(checkpoint: Path) -> tuple[Path, dict[str, torch.Tensor] | None]:
    """Resolve an official DA3 directory or an ft_da3 training checkpoint."""
    if not checkpoint.is_file():
        return checkpoint, None
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != "ft_da3_v1":
        raise ValueError(f"Unsupported DA3 checkpoint file: {checkpoint}")
    base = Path(payload["config"]["paths"]["checkpoint"]).expanduser().resolve()
    learned = payload["model"]
    if not learned or any(not name.startswith("network.") for name in learned):
        raise ValueError(f"Invalid ft_da3 model state: {checkpoint}")
    return base, {name.removeprefix("network."): value for name, value in learned.items()}


def _load_finetuned_anyview(model: nn.Module, learned: dict[str, torch.Tensor]) -> None:
    """Overlay the trained any-view branch, allowing only shared-parameter aliases."""
    branch = model.da3
    result = branch.load_state_dict(learned, strict=False)
    current = branch.state_dict(keep_vars=True)
    loaded_storages = {current[name].data_ptr() for name in learned if name in current}
    missing = [name for name in result.missing_keys if current[name].data_ptr() not in loaded_storages]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"ft_da3 weight mismatch: missing={missing}, unexpected={result.unexpected_keys}")


class DepthAnything3Runner:
    """Minimal local DA3 wrapper used only for depth and camera inference."""

    supports_pointcloud_refinement = True
    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device,
        precision: str,
        *,
        load_weights: bool = True,
        parameter_dtype: str | torch.dtype | None = None,
        head_chunk_size: int | None = None,
        image_size: int | None = None,
        bilateral_upsample: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint).expanduser().resolve()
        checkpoint, finetuned_state = _resolve_da3_checkpoint(checkpoint)
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"DA3 checkpoint directory is missing: {checkpoint}")
        source_root = checkpoint.parent / "Depth-Anything-3" / "src"
        metadata_path = checkpoint / "finetune_metadata.json"
        if not source_root.is_dir() and metadata_path.is_file():
            # Fine-tuned exports live under the experiment output directory.
            # Resolve the matching implementation beside their original base.
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            base = Path(metadata["base"]).expanduser().resolve()
            source_root = base.parent / "Depth-Anything-3" / "src"
        if source_root.is_dir() and str(source_root) not in sys.path:
            # The checkpoint ships the matching implementation; prefer it to
            # an unrelated globally installed DA3 package.
            sys.path.insert(0, str(source_root))
        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf

        self.device = device
        self.precision = precision
        self.parameter_dtype = _resolve_frozen_parameter_dtype(device, parameter_dtype)
        self.image_size = image_size
        self.bilateral_upsample = bool(bilateral_upsample)
        self.last_inference_metadata: dict[str, object] = {}
        config_path = checkpoint / "config.json"
        try:
            config_payload = json.loads(config_path.read_text(encoding="utf-8"))
            config_payload = copy.deepcopy(config_payload["config"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid DA3 checkpoint config: {config_path}") from exc
        if not isinstance(config_payload, dict):
            raise ValueError(f"Invalid DA3 model config mapping: {config_path}")
        # The stage-1 path never requests Gaussian splats.  Omitting that
        # optional adapter also avoids importing DA3's export-only pose_align
        # dependency (evo) and skips several hundred unused parameters.
        anyview = config_payload.get("anyview")
        if isinstance(anyview, dict):
            anyview.pop("gs_head", None)
            anyview.pop("gs_adapter", None)
        self.model = create_object(OmegaConf.create(config_payload))
        if load_weights:
            from safetensors.torch import load_file

            weights_path = checkpoint / "model.safetensors"
            if not weights_path.is_file():
                raise FileNotFoundError(f"DA3 weights are missing: {weights_path}")
            raw_state = load_file(str(weights_path), device="cpu")
            state = {
                (name[6:] if name.startswith("model.") else name): value
                for name, value in raw_state.items()
            }
            # The DA3 checkpoint contains shared auxiliary LayerNorm
            # parameters.  ``load_state_dict(strict=False)`` may report the
            # omitted aliases as missing even though the canonical shared
            # parameter was loaded successfully.
            self.model.load_state_dict(state, strict=False)
            del raw_state
            del state
            if finetuned_state is not None:
                _load_finetuned_anyview(self.model, finetuned_state)
                del finetuned_state
        # DA3 deliberately disables autocast around its depth heads.  Keep
        # those small heads in FP32, cast the two large feature backbones to
        # the requested reduced dtype, and convert their feature lists back to
        # FP32 at the head boundary.  This preserves DA3's numerical contract
        # while removing most of the 6+ GiB FP32 backbone footprint.
        self.model.to(device=device)
        if head_chunk_size is not None:
            if int(head_chunk_size) < 1:
                raise ValueError("head_chunk_size must be positive")
            # Both DPT heads are frame-independent. Chunking here preserves
            # the joint multi-view backbone and avoids modifying vendor code.
            for branch_name in ("da3", "da3_metric"):
                branch = getattr(self.model, branch_name, None)
                head = getattr(branch, "head", None)
                if head is not None:
                    head.forward = partial(head.forward, chunk_size=int(head_chunk_size))
        self._head_cast_hooks: list[torch.utils.hooks.RemovableHandle] = []
        if self.parameter_dtype != torch.float32:
            for branch_name in ("da3", "da3_metric"):
                branch = getattr(self.model, branch_name, None)
                if branch is None:
                    continue
                backbone = getattr(branch, "backbone", None)
                if backbone is not None:
                    backbone.to(dtype=self.parameter_dtype)
                head = getattr(branch, "head", None)
                if head is not None:
                    self._head_cast_hooks.append(
                        head.register_forward_pre_hook(_cast_feature_args_to_fp32)
                    )
                cam_dec = getattr(branch, "cam_dec", None)
                if cam_dec is not None:
                    self._head_cast_hooks.append(
                        cam_dec.register_forward_pre_hook(_cast_feature_args_to_fp32)
                    )
        self.model.requires_grad_(False)
        self.model.eval()

    def close(self) -> None:
        pass

    def _autocast(self):
        # If frozen parameters are BF16/FP16 while the trainable model is
        # explicitly requested in FP32, DA3 still needs an autocast region to
        # accept FP32 image inputs.  Prefer the parameter dtype in that case.
        if self.device.type == "cuda" and self.parameter_dtype != torch.float32:
            enabled = True
            dtype = self.parameter_dtype
        else:
            enabled = self.device.type == "cuda" and self.precision != "fp32"
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast(self.device.type, dtype=dtype, enabled=enabled)

    @torch.no_grad()
    def infer(
        self,
        images: torch.Tensor,
        *,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        image_size: int | None = None,
        bilateral_upsample: bool | None = None,
        return_confidence: bool = False,
    ):
        """Return metric depth (and optional confidence) plus cameras/K in depth pixels.

        Optional cameras are [V,4,4] world-to-camera (metres) and [V,3,3]
        K in input-image integer pixel centres. When multi-view cameras with a
        non-degenerate baseline are supplied, run the camera-conditioned any-view
        branch directly and recover metric scale from camera poses via Sim(3)
        Umeyama alignment, bypassing monocular focal/300 bias and sky clamping.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DA3 images must have shape [V,3,H,W]")
        if (extrinsics is None) != (intrinsics is None):
            raise ValueError("DA3 camera conditioning requires both extrinsics and intrinsics")
        effective_image_size = (
            getattr(self, "image_size", None) if image_size is None else image_size
        )
        use_bilateral = (
            bool(getattr(self, "bilateral_upsample", False))
            if bilateral_upsample is None
            else bool(bilateral_upsample)
        )
        input_height, input_width = (int(images.shape[-2]), int(images.shape[-1]))
        source_images = images.detach().float() if use_bilateral else None
        images = resize_da3_images(images, image_size=effective_image_size).float()
        camera_kwargs = {}
        extrinsics_gt_np: np.ndarray | None = None
        use_pose_scale = False
        if extrinsics is not None:
            views = images.shape[0]
            if extrinsics.shape != (views, 4, 4) or intrinsics.shape != (views, 3, 3):
                raise ValueError("DA3 input cameras must have shapes [V,4,4] and [V,3,3]")
            if views >= 2:
                extrinsics_gt_np = extrinsics.detach().cpu().float().numpy()
                use_pose_scale = _has_valid_camera_baseline(extrinsics_gt_np)
            extrinsics = extrinsics.to(device=self.device, dtype=torch.float32)[None].clone()
            intrinsics = resize_intrinsics(
                intrinsics.to(device=self.device, dtype=torch.float32)[None],
                (input_height, input_width),
                images.shape[-2:],
            )
            # Match DA3's public API camera normalization for conditioning;
            # retain the original metric translations for unprojection.
            model_extrinsics = extrinsics @ torch.linalg.inv(extrinsics[:, :1])
            camera_centers = torch.linalg.inv(model_extrinsics)[..., :3, 3]
            baseline = camera_centers.norm(dim=-1).median().clamp_min(0.1)
            model_extrinsics[..., :3, 3] /= baseline
            camera_kwargs = {"extrinsics": model_extrinsics, "intrinsics": intrinsics.clone()}
        mean = torch.tensor(self._MEAN, device=images.device, dtype=images.dtype)[
            None, :, None, None
        ]
        std = torch.tensor(self._STD, device=images.device, dtype=images.dtype)[
            None, :, None, None
        ]
        input_dtype = self.parameter_dtype if self.parameter_dtype != torch.float32 else torch.float32
        model_images = ((images - mean) / std)[None].to(
            self.device, dtype=input_dtype, non_blocking=True
        )
        anyview_branch = getattr(self.model, "da3", None) if use_pose_scale else None
        branch_used = "anyview" if callable(anyview_branch) else "nested"
        with self._autocast():
            if callable(anyview_branch):
                output = anyview_branch(
                    model_images,
                    ref_view_strategy="first",
                    **camera_kwargs,
                )
            else:
                output = self.model(
                    model_images,
                    ref_view_strategy="first",
                    **camera_kwargs,
                )
        pose_align_meta: dict[str, object] | None = None
        pose_scale_factor = 1.0
        if use_pose_scale and extrinsics_gt_np is not None:
            pred_ext = output.get("extrinsics") if hasattr(output, "get") else getattr(output, "extrinsics", None)
            if pred_ext is not None:
                try:
                    scale, pose_align_meta = align_pose_scale(
                        pred_ext[0].detach().float().cpu().numpy(),
                        extrinsics_gt_np,
                    )
                    pose_scale_factor = float(scale)
                except ValueError:
                    if callable(anyview_branch):
                        branch_used = "nested_fallback"
                        with self._autocast():
                            output = self.model(
                                model_images,
                                ref_view_strategy="first",
                                **camera_kwargs,
                            )
        depth = output["depth"]
        if pose_scale_factor != 1.0:
            depth = depth.float() * pose_scale_factor
        if depth.ndim == 5 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 4:
            raise RuntimeError(f"DA3 returned invalid depth shape {tuple(depth.shape)}")
        if depth.shape[0] != 1:
            raise ValueError("DepthAnything3Runner currently requires one scene per batch")
        raw_conf = output.get("depth_conf") if hasattr(output, "get") else getattr(output, "depth_conf", None)
        if raw_conf is not None and raw_conf.ndim == 5 and raw_conf.shape[2] == 1:
            raw_conf = raw_conf[:, :, 0]
        raw_depth_size = tuple(depth.shape[-2:])
        if use_bilateral and source_images is not None:
            conf_lr = (
                raw_conf[0].float()
                if raw_conf is not None
                else torch.ones_like(depth[0], dtype=torch.float32)
            )
            depth_hr, conf_out = bilateral_conf_upsample(
                depth[0].float(), conf_lr, source_images, radius=2
            )
            depth = depth_hr[None]
        else:
            conf_out = (
                raw_conf[0].float()
                if raw_conf is not None
                else torch.ones_like(depth[0], dtype=torch.float32)
            )
        if extrinsics is None:
            extrinsics = output.get("extrinsics")
            intrinsics = output.get("intrinsics")
            if intrinsics is not None and tuple(depth.shape[-2:]) != raw_depth_size:
                intrinsics = resize_intrinsics(
                    intrinsics.float(), raw_depth_size, depth.shape[-2:]
                )
        else:
            # K must follow the depth raster even if a model changes its size.
            intrinsics = resize_intrinsics(intrinsics, images.shape[-2:], depth.shape[-2:])
        if extrinsics is None or intrinsics is None:
            raise RuntimeError("DA3 did not return camera extrinsics and intrinsics")
        if extrinsics.ndim != 4 or extrinsics.shape[-2:] not in {(3, 4), (4, 4)}:
            raise RuntimeError(
                f"DA3 returned invalid extrinsics shape {tuple(extrinsics.shape)}"
            )
        if extrinsics.shape[-2:] == (3, 4):
            homogeneous = torch.zeros(
                (*extrinsics.shape[:-2], 4, 4),
                device=extrinsics.device,
                dtype=extrinsics.dtype,
            )
            homogeneous[..., :3, :] = extrinsics
            homogeneous[..., 3, 3] = 1.0
            extrinsics = homogeneous
        if intrinsics.ndim != 4 or intrinsics.shape[-2:] != (3, 3):
            raise RuntimeError(
                f"DA3 returned invalid intrinsics shape {tuple(intrinsics.shape)}"
            )
        if depth.shape[:2] != extrinsics.shape[:2] or depth.shape[:2] != intrinsics.shape[:2]:
            raise RuntimeError("DA3 depth and camera view counts do not match")
        if not torch.isfinite(depth).any():
            raise RuntimeError("DA3 returned no finite metric depth")
        if not torch.isfinite(extrinsics).all() or not torch.isfinite(intrinsics).all():
            raise RuntimeError("DA3 returned non-finite camera parameters")
        self.last_inference_metadata = {
            "branch": branch_used,
            "model_input_size": tuple(images.shape[-2:]),
            "depth_upsampling": "rgb_conf_bilateral" if use_bilateral else "native",
            "pose_scale_alignment": pose_align_meta,
        }
        # DA3 extrinsics are world-to-camera.  E_i @ inv(E_0) maps points from
        # the first DA3 camera frame into camera i, matching PCOS's convention.
        first_inverse = torch.linalg.inv(extrinsics[:, :1].float())
        camera_from_first = extrinsics.float() @ first_inverse
        if return_confidence:
            return (
                depth[0].float().detach(),
                conf_out.float().detach(),
                camera_from_first[0].detach(),
                intrinsics[0].float().detach(),
            )
        return (
            depth[0].float().detach(),
            camera_from_first[0].detach(),
            intrinsics[0].float().detach(),
        )
