"""DA3 depth observations in the clean GT first-camera frame."""
from types import SimpleNamespace

import torch

from .coordinate_adapter import compile_camera_intrinsics
from .gt_geometry import NoisyGTGeometry
from .raster_geometry import resize_depth


def calibrate_depths(depth: torch.Tensor, truth: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Fit ``truth ~= scale * depth + shift`` jointly over selected views.

    Both inputs are camera-Z depths [V,H,W]. Resize predictions to the GT
    raster, then fit in float64 using at most 16384 deterministic finite,
    positive correspondences per view. Apply the same scalar scale and shift
    to every valid prediction, including pixels without GT support. Invalid
    predictions and nonpositive corrected depths become zero.

    Pixel rays are preserved: callers unproject with unchanged GT cameras/K.
    No point-cloud transform, reprojection, z-buffer or GT hole filling is used.
    """
    if depth.ndim != 3 or truth.ndim != 3 or len(depth) != len(truth) or len(depth) == 0:
        raise ValueError("DA3 calibration requires depth and truth shaped [V,H,W] with matching nonempty views")
    prediction_size = tuple(depth.shape[-2:])
    size = tuple(truth.shape[-2:])
    depth = resize_depth(depth, size)
    predicted, target = [], []
    for d, gt in zip(depth, truth):
        valid = torch.isfinite(d) & (d > 0) & torch.isfinite(gt) & (gt > 0)
        indices = valid.flatten().nonzero().flatten()
        indices = indices[::max(1, (len(indices) + 16383) // 16384)]
        predicted.append(d.flatten()[indices])
        target.append(gt.flatten()[indices])
    p, q = torch.cat(predicted).double(), torch.cat(target).double()
    if len(p) < 32:
        raise ValueError("DA3 calibration requires at least 32 valid depth correspondences")
    pc, qc = p.mean(), q.mean()
    scale = ((p - pc) * (q - qc)).sum() / (p - pc).square().sum()
    shift = qc - scale * pc
    if not torch.isfinite(scale) or scale <= 0 or not torch.isfinite(shift):
        raise ValueError("DA3 calibration has no finite positive scale")

    result = torch.where(
        torch.isfinite(depth) & (depth > 0),
        (depth * scale.float() + shift.float()).clamp_min(0), 0.,
    )
    return result, {
        "method": "global_depth_scale_shift",
        "prediction_size": prediction_size, "geometry_size": size,
        "depth_resize": "validity_aware_bilinear",
        "scale": float(scale), "shift": float(shift),
        "correspondences": len(p), "gt_cameras_unchanged": True,
    }


class CalibratedDA3Geometry:
    """Lazy frozen DA3 provider shared by training and pipeline.

    ``camera_source`` selects inference conditioning; output geometry always
    uses the clean GT cameras and intrinsics, independently of DA3 cameras.
    Set ``calibrate_to_gt=True`` to fit scale and shift to GT depth.
    """

    def __init__(
        self,
        checkpoint,
        precision,
        *,
        parameter_dtype=None,
        camera_source="gt",
        head_chunk_size=None,
        bilateral_upsample: bool = True,
        calibrate_to_gt: bool = False,
    ):
        self.checkpoint = checkpoint
        self.precision = precision
        self.parameter_dtype = parameter_dtype or precision
        self.camera_source = camera_source
        self.head_chunk_size = head_chunk_size
        self.bilateral_upsample = bool(bilateral_upsample)
        self.calibrate_to_gt = calibrate_to_gt
        self.runner = None

    @torch.inference_mode()
    def __call__(self, *, scene, frames, truth_depth, seed, device, images):
        from multi_view_trellisv2_common.da3 import DepthAnything3Runner

        truth, cameras, intrinsics, metadata = NoisyGTGeometry(SimpleNamespace(depth_noise_std=0.))(
            scene=scene, frames=frames, truth_depth=truth_depth, seed=seed, device=device)
        if self.runner is None:
            self.runner = DepthAnything3Runner(
                self.checkpoint, torch.device(device), self.precision,
                parameter_dtype=self.parameter_dtype,
                head_chunk_size=self.head_chunk_size,
                bilateral_upsample=self.bilateral_upsample)
        conditioning = {}
        if self.camera_source == "gt":
            image_intrinsics = torch.as_tensor(
                compile_camera_intrinsics(frames, tuple(images.shape[-2:])),
                device=device, dtype=torch.float32)
            image_intrinsics[:, :2, 2] -= 0.5
            conditioning = dict(extrinsics=cameras, intrinsics=image_intrinsics)
        extra = (
            {"bilateral_upsample": self.bilateral_upsample}
            if getattr(self.runner, "supports_pointcloud_refinement", False)
            else {}
        )
        depth, _, _ = self.runner.infer(images.to(device), **conditioning, **extra)
        if self.calibrate_to_gt:
            depth, calibration = calibrate_depths(depth, truth)
            geometry_source = "calibrated_da3"
        else:
            depth = resize_depth(depth, tuple(truth.shape[-2:]))
            calibration = None
            geometry_source = "da3_uncalibrated"
        metadata.update(geometry_source=geometry_source, checkpoint=str(self.checkpoint),
                        camera_source=self.camera_source, depth_calibration=calibration)
        metadata.pop("geometry_noise", None)
        return depth, cameras, intrinsics, metadata
