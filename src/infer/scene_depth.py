"""Prepare GT camera-Z or uncalibrated DA3 depth for the ours pipeline."""

import numpy as np

from multi_view_trellisv2_common.coordinate_adapter import (
    compile_camera_intrinsics,
    compile_first_camera_targets,
)
from multi_view_trellisv2_common.da3 import (
    _has_valid_camera_baseline,
    clean_pointcloud_depth,
    refine_mask_edges_on_depth,
)
from multi_view_trellisv2_common.gt_geometry import GEOMETRY_CONTRACT
from multi_view_trellisv2_common.raster_geometry import resize_depth
from pipeline.depth.providers import DepthObservation


DA3_SCENE_HIGHRES_TARGET = 1008
DA3_SCENE_HIGHRES_MIN_EDGE = 256


def prepare_depth(source, rasters, device, da3=None):
    import torch

    size = tuple(rasters.rgb.shape[1:3])
    _, _, relative = compile_first_camera_targets(source.frames, source.source_subset)
    k = compile_camera_intrinsics(source.frames, size)
    # Raster K is expressed at x+.5/y+.5; DA3 and DTT use integer indices.
    k[:, :2, 2] -= 0.5
    cameras = torch.as_tensor(relative, dtype=torch.float32)
    intrinsics = torch.as_tensor(k, dtype=torch.float32)
    da3_inference_meta = None
    if rasters.truth is not None:
        depth = torch.from_numpy(rasters.truth)
        mode = "gt"
    else:
        images = torch.from_numpy(rasters.rgb).permute(0, 3, 1, 2).float().div_(255)
        with torch.inference_mode():
            if getattr(da3, "supports_pointcloud_refinement", False):
                configured_size = getattr(da3, "image_size", None)
                if configured_size is not None:
                    infer_size = configured_size
                elif min(size) >= DA3_SCENE_HIGHRES_MIN_EDGE and max(size) < DA3_SCENE_HIGHRES_TARGET:
                    infer_size = DA3_SCENE_HIGHRES_TARGET
                else:
                    infer_size = None
                dense_depth, depth_conf, _, _ = da3.infer(
                    images.to(device),
                    extrinsics=cameras,
                    intrinsics=intrinsics,
                    image_size=infer_size,
                    bilateral_upsample=True,
                    return_confidence=True,
                )
                if tuple(dense_depth.shape[-2:]) != size:
                    dense_depth = resize_depth(dense_depth, size)
                dense_np = dense_depth.detach().cpu().float().numpy()
                conf_np = depth_conf.detach().cpu().float().numpy()
                if len(source.frames) >= 2 and _has_valid_camera_baseline(relative):
                    pc_np = clean_pointcloud_depth(dense_np, conf_np, relative, k)
                else:
                    pc_np = dense_np.copy()
                if rasters.instances is not None:
                    pc_np, clean_instances = refine_mask_edges_on_depth(
                        pc_np,
                        rasters.instances,
                        dense_depth=dense_np,
                        depth_conf=conf_np,
                    )
                    rasters.instances = clean_instances
                depth = torch.from_numpy(pc_np)
                da3_inference_meta = {
                    **dict(getattr(da3, "last_inference_metadata", {}) or {}),
                    "pointcloud_valid_fraction": float((pc_np > 0).mean()),
                }
            else:
                depth, _, _ = da3.infer(images.to(device), extrinsics=cameras, intrinsics=intrinsics)
                # Restore the supplied image raster without fitting scale or shift.
                depth = resize_depth(depth, size)
        mode = "da3"

    metadata = {
        "geometry_source": "da3_uncalibrated" if mode == "da3" else "gt",
        "geometry_rebase": GEOMETRY_CONTRACT,
        "gt_camera_from_first": relative,
        "gt_intrinsics": np.asarray(k),
        "truth_depth": [] if rasters.truth is None else list(rasters.truth),
        "depth_calibration": None,
        "camera_source": "gt",
        "depth_convention": "camera_z",
    }
    if da3_inference_meta is not None:
        metadata["da3_inference"] = da3_inference_meta
    return DepthObservation(depth.cpu(), cameras, intrinsics, mode, metadata)
