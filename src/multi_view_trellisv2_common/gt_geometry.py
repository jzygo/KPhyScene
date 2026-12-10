"""Noisy GT observations in the *clean* first OpenCV camera frame.

Lengths are metres for formal scenes and source scene units for MIDI 3DFRONT.
Noise corrupts observations only; it never changes the target/world gauge.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .coordinate_adapter import compile_camera_intrinsics, compile_first_camera_targets


GEOMETRY_SOURCE = "noisy_gt"
GEOMETRY_CONTRACT = "clean_gt_first_camera_v1"
_DEPTH_RADIAL_FIX_SCHEMA = "prepared_depth_radial_camera_z_fix_v1"


def _camera_ray_norm_for_depth(height: int, width: int, intrinsic: np.ndarray) -> np.ndarray:
    """Return the pixel-center ray norm used by the legacy depth exporter."""
    u = np.arange(width, dtype=np.float32) + 0.5
    v = np.arange(height, dtype=np.float32) + 0.5
    x = (u - float(intrinsic[0, 2])) / float(intrinsic[0, 0])
    y = (v - float(intrinsic[1, 2])) / float(intrinsic[1, 1])
    return np.sqrt(1.0 + y[:, None] ** 2 + x[None, :] ** 2)


def camera_z_depths(scene, frames, depths):
    """Validate camera-Z encoding; repair only explicitly flagged legacy rasters.

    MIDI's EXR is already camera-Z, encoded by pipeline.datasets.front3d at 0.001
    source units per PNG value. It must not be divided by the ray norm.
    Formal PNGs have already been decoded from millimetres by DTT. Both old
    and fixed nvdiffrast exporters use the same renderer name; absence of a
    repair marker does NOT imply a broken raster. Honour the camera-Z
    contract unless a frame explicitly requests the legacy repair.
    """
    path = Path(scene["_dtt_root"]) / "render/depth_metadata.json"
    metadata = (scene["depth_metadata"] if scene["subset"] == "art" else
                json.loads(path.read_text(encoding="utf-8")))
    if (metadata.get("schema_version") != "prepared_metric_depth_v1"
            or metadata.get("depth_convention") != "camera_z"):
        raise ValueError(f"expected committed camera-Z depth: {path}")
    if scene["subset"] == "3DFRONT":
        if metadata.get("encoding_scale") != 0.001:
            raise ValueError(f"invalid 3DFRONT depth encoding: {path}")
    else:
        expected = dict(format="png", dtype="uint16", unit="millimeter",
                        meters_per_stored_unit=0.001, invalid_value=0)
        if any(metadata.get("storage", {}).get(k) != v for k, v in expected.items()):
            raise ValueError(f"invalid metric depth encoding: {path}")
    already_repaired = (metadata.get("repair") or {}).get("schema") == _DEPTH_RADIAL_FIX_SCHEMA
    result = []
    repaired = False
    if len(frames) != len(depths) or not frames:
        raise ValueError("GT depth is required for every selected frame")
    for frame, value in zip(frames, depths):
        if value is None:
            raise ValueError("GT depth is required for every selected frame")
        depth = np.array(value, dtype=np.float32, copy=True)
        if depth.ndim != 2:
            raise ValueError("GT depth must be a scalar raster")
        if (frame.get("metric_depth") or {}).get("apply_radial_camera_z_fix", False) and not already_repaired:
            repaired = True
            intrinsic = compile_camera_intrinsics([frame], depth.shape)[0]
            depth *= _camera_ray_norm_for_depth(*depth.shape, intrinsic)
        valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
        result.append(np.where(valid, depth, 0).astype(np.float32))
    return result, repaired


class NoisyGTGeometry:
    """DTT geometry provider; no image-model inference or global RNG state."""

    def __init__(self, config):
        self.depth_std = float(config.depth_noise_std)

    def __call__(self, *, scene, frames, truth_depth, seed, device, images=None):
        clean, repaired = camera_z_depths(scene, frames, truth_depth)
        depth = torch.from_numpy(np.stack(clean))
        _, _, cameras = compile_first_camera_targets(frames, scene["subset"])
        intrinsics = compile_camera_intrinsics(frames, tuple(depth.shape[-2:]))
        # Render K uses pixel centres (x+.5,y+.5); DTT unprojects integer
        # tensor indices. This shift makes both projection conventions exact.
        intrinsics[:, :2, 2] -= 0.5
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        valid = torch.isfinite(depth) & (depth > 0)
        depth = torch.where(valid, (depth + self.depth_std * torch.randn(
            depth.shape, generator=generator)).clamp_min(1e-4), torch.zeros_like(depth))

        # Keep the first-camera gauge and every relative pose exact.
        camera_tensor = torch.as_tensor(cameras, dtype=torch.float32)
        metadata = {
            "geometry_source": GEOMETRY_SOURCE,
            "geometry_rebase": GEOMETRY_CONTRACT,
            "gt_camera_from_first": cameras,
            "gt_intrinsics": intrinsics,
            "truth_depth": clean,
            "depth_radial_repair_applied": repaired,
            "depth_convention": "camera_z",
            "intrinsic_pixel_convention": "integer_indices_from_render_pixel_centres",
            "distance_unit": scene.get("scene", {}).get("distance_unit", "meter"),
            "geometry_noise": {"depth_noise_std": self.depth_std,
                               "camera_translation_noise_std": 0.0,
                               "camera_rotation_noise_std": 0.0,
                               "rotation_unit": "radian", "seed": int(seed)},
        }
        return depth.to(device), camera_tensor.to(device), torch.as_tensor(
            intrinsics, dtype=torch.float32, device=device), metadata
