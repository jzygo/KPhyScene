"""Shared camera-Z depth observations; model loading is lazy and scoped."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
import gc


@dataclass
class DepthObservation:
    depth: Any                 # CPU tensors; [V,H,W]
    camera_from_first: Any      # [V,4,4], OpenCV axes
    intrinsics: Any             # [V,3,3]
    source: str
    metadata: dict

    def tensors(self, device):
        return tuple(value.to(device) for value in (self.depth, self.camera_from_first, self.intrinsics))

    def infer(self, images, **kwargs):
        """Reuse prepared DA3 observations through DTT's existing runner API."""
        if len(images) != len(self.depth):
            raise ValueError("prepared depth and DTT view counts differ")
        return self.tensors(images.device)

    def __call__(self, *, frames, device, **kwargs):
        """Reuse prepared observations through DTT's geometry-provider API."""
        if len(frames) != len(self.depth):
            raise ValueError("geometry provider requires matching views")
        return (*self.tensors(device), self.metadata)


def prepare_depth(source, rgb, config, seed, device, timer=None):
    import torch
    from multi_view_trellisv2_common.scene_io import FrameSource
    from contextlib import nullcontext
    from multi_view_trellisv2_common.gt_geometry import NoisyGTGeometry

    reader = FrameSource(source.root)
    values = [reader.load_metric_depth(frame) for frame in source.frames]
    if config.inference.depth_source == "gt":
        provider = NoisyGTGeometry(SimpleNamespace(depth_noise_std=0.))
        images = None
    else:
        from multi_view_trellisv2_common.da3 import DepthAnything3Runner
        from multi_view_trellisv2_common.da3_geometry import CalibratedDA3Geometry
        provider = CalibratedDA3Geometry(
            config.depth.da3_checkpoint, config.depth.precision,
            parameter_dtype=config.depth.parameter_dtype, camera_source=config.depth.camera_source,
            calibrate_to_gt=False)
        provider.runner = DepthAnything3Runner(
            config.depth.da3_checkpoint, device, config.depth.precision,
            parameter_dtype=config.depth.parameter_dtype)
        images = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float().div_(255)
    timing = timer.measure("da3") if timer and images is not None else nullcontext()
    with torch.inference_mode(), timing:
        depth, cameras, intrinsics, metadata = provider(
            scene=source.scene, frames=source.frames, truth_depth=values,
            seed=seed, device=device, images=images)
    del provider, images
    result = DepthObservation(depth.detach().cpu(), cameras.detach().cpu(), intrinsics.detach().cpu(),
                              config.inference.depth_source, metadata)
    del depth, cameras, intrinsics
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
