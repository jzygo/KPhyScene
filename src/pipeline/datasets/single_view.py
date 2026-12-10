"""Shared identity and camera conventions for single-image methods."""
import numpy as np

from depth_to_translation.data import _normalize_background_registry
from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv


def foreground_objects(inputs):
    present = set(map(int, np.unique(inputs.instances[0])))
    registry = _normalize_background_registry(inputs.source.scene["objects"])
    return [dict(mask_id=int(obj["mask_id"]), object_id=str(obj["object_id"]),
                 category=obj.get("category", ""))
            for obj in sorted(registry, key=lambda obj: int(obj["mask_id"]))
            if not obj["is_background"] and int(obj["mask_id"]) in present]


def single_view_camera(inputs):
    """Map prepared OpenCV camera coordinates to the dataset world."""
    anchor = camera_to_world_opencv(inputs.source.frames[0]["camera"], inputs.source.source_subset)
    return anchor @ np.linalg.inv(inputs.depth.camera_from_first[0].numpy())
