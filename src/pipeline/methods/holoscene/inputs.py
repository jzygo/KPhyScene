"""Write prepared shared observations in HoloScene's RGB-D/instance format."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from depth_to_translation.data import _normalize_background_registry
from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv
from pipeline.runtime.io import _json_dump


def prepare_input(inputs, dest, image_size, max_objects=64):
    """Consume only prepared depth/cameras; preserve GT identities separately."""
    dest = Path(dest)
    size = int(image_size)
    limit = int(max_objects)
    rgb, masks = inputs.rgb, inputs.instances
    depth = inputs.depth.depth.numpy()
    cameras = inputs.depth.camera_from_first.numpy().astype(np.float64)
    intrinsics = inputs.depth.intrinsics.numpy().astype(np.float64)
    count = len(inputs.source.frames)
    registry = _normalize_background_registry(inputs.source.scene["objects"])
    present = set(map(int, np.unique(masks)))
    foreground = sorted((obj for obj in registry if not obj["is_background"]
                         and int(obj["mask_id"]) in present), key=lambda obj: int(obj["mask_id"]))
    if not foreground:
        raise ValueError("HoloScene selected views contain no visible foreground instances")
    # Every predicted camera is relative to this one real anchor. Later GT poses
    # and source depth files are deliberately not consulted here.
    first = camera_to_world_opencv(inputs.source.frames[0]["camera"], inputs.source.source_subset)
    poses = first[None] @ np.linalg.inv(cameras)
    lower = poses[:, :3, 3].min(axis=0)
    upper = poses[:, :3, 3].max(axis=0)
    valid_count = 0
    for values, k, pose in zip(depth, intrinsics, poses):
        valid = np.isfinite(values) & (values > 0)
        yy, xx = np.nonzero(valid)
        if not len(xx):
            continue
        z = values[valid].astype(np.float64)
        rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
        points = (rays * (z / rays[:, 2])[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        lower, upper = np.minimum(lower, points.min(axis=0)), np.maximum(upper, points.max(axis=0))
        valid_count += len(points)
    if not valid_count:
        raise ValueError("HoloScene prepared depth contains no finite positive pixels")
    center = (lower + upper) / 2
    scale = float(1.1 * np.max(upper - lower))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("HoloScene prepared scene has degenerate spatial bounds")
    nearest = cv2.INTER_NEAREST_EXACT
    resized_depth = np.stack([cv2.resize(values.astype(np.float32), (size, size), interpolation=nearest)
                              for values in depth])
    mh, mw = masks.shape[1:]
    locations = cv2.resize(np.arange(mh * mw, dtype=np.int32).reshape(mh, mw),
                           (size, size), interpolation=nearest)
    resized_masks = masks.reshape(count, -1)[:, locations]
    valid_depth = np.isfinite(resized_depth) & (resized_depth > 0)
    max_pixels = {int(obj["mask_id"]): int(np.count_nonzero(valid_depth & (resized_masks == int(obj["mask_id"])),
                 axis=(1, 2)).max()) for obj in foreground}
    ineligible = [int(obj["mask_id"]) for obj in foreground if max_pixels[int(obj["mask_id"])] < 8]
    foreground = [obj for obj in foreground if max_pixels[int(obj["mask_id"])] >= 8]
    if not foreground:
        raise ValueError("HoloScene has no foreground with at least 8 valid depth pixels in a resized view")
    omitted = [int(obj["mask_id"]) for obj in foreground[limit:]]
    foreground = foreground[:limit]
    if len(foreground) > 255:
        raise ValueError("HoloScene PNG masks support at most 255 foreground instances")
    matches = [dict(native_object_id=index + 1, mask_id=int(obj["mask_id"]),
                    object_id=obj["object_id"], category=obj.get("category", ""))
               for index, obj in enumerate(foreground)]
    for folder in ["images", "depth", "instance_mask", "normal"]:
        (dest / folder).mkdir(parents=True, exist_ok=True)
    frames = []
    dh, dw = depth.shape[1:]
    resize_k = np.array([[size / dw, 0, (size / dw - 1) / 2],
                         [0, size / dh, (size / dh - 1) / 2], [0, 0, 1]])
    for index in range(count):
        name = f"{index:04d}"
        Image.fromarray(cv2.resize(rgb[index], (size, size), interpolation=cv2.INTER_LINEAR)).save(dest / "images" / f"{name}.png")
        np.save(dest / "depth" / f"{name}.npy", resized_depth[index], allow_pickle=False)
        raw = np.full((size, size), 255, dtype=np.uint8)
        for match in matches:
            raw[resized_masks[index] == match["mask_id"]] = match["native_object_id"] - 1
        Image.fromarray(raw).save(dest / "instance_mask" / f"{name}.png")
        pose_gl = poses[index].copy()
        pose_gl[:3, 1:3] *= -1
        k = resize_k @ intrinsics[index]
        frames.append(dict(file_path=f"images/{name}.png", depth_path=f"depth/{name}.npy",
                           instance_mask_path=f"instance_mask/{name}.png", normal_path=f"normal/{name}.png",
                           view_index=int(inputs.source.frames[index]["view_index"]),
                           transform_matrix=pose_gl.tolist(), intrinsics=k.tolist()))
    k = np.array(frames[0]["intrinsics"])
    _json_dump(dest / "transforms.json", dict(w=size, h=size, fl_x=float(k[0, 0]), fl_y=float(k[1, 1]),
               cx=float(k[0, 2]), cy=float(k[1, 2]), scene_center=center.tolist(), scene_scale=scale,
               depth_source=inputs.depth.source, frames=frames))
    _json_dump(dest / "matching.json", dict(schema="holoscene_inputs_v1", instance_source="gt",
               depth_source=inputs.depth.source, matched_count=len(matches), matches=matches,
               omitted_visible_mask_ids=omitted, ineligible_visible_mask_ids=ineligible,
               minimum_valid_depth_pixels=8, max_valid_depth_pixels_by_mask_id=max_pixels))
    return dest
