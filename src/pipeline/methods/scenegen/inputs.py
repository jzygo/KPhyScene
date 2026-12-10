"""Prepare official SceneGen RGBA object images and full-frame mask prompts."""
from pathlib import Path

import numpy as np
from PIL import Image

from depth_to_translation.data import _normalize_background_registry
from pipeline.runtime.io import _json_dump


def prepare_input(inputs, dest, max_objects):
    dest = Path(dest)
    dest.mkdir(parents=True)
    present = set(map(int, np.unique(inputs.instances)))
    registry = _normalize_background_registry(inputs.source.scene["objects"])
    foreground = [dict(mask_id=int(obj["mask_id"]), object_id=str(obj["object_id"]),
                       category=obj.get("category", ""))
                  for obj in sorted(registry, key=lambda obj: int(obj["mask_id"]))
                  if not obj["is_background"] and int(obj["mask_id"]) in present]
    objects = foreground[:max_objects]
    if not objects:
        raise ValueError("SceneGen requires at least one visible foreground object")
    matches = [dict(obj, native_object_id=index) for index, obj in enumerate(objects)]
    views = [f"views/{index:04d}" for index in range(len(inputs.rgb))]
    for obj in matches:
        areas = [int(np.count_nonzero(mask == obj["mask_id"])) for mask in inputs.instances]
        best = int(np.argmax(areas))
        obj.update(mask_pixel_counts=areas,
                   appearance_view_indices=[index if area else best for index, area in enumerate(areas)])
    for index, (rgb, instances) in enumerate(zip(inputs.rgb, inputs.instances)):
        view_dir = dest / views[index]
        view_dir.mkdir(parents=True)
        Image.fromarray(rgb).save(view_dir / "scene.png")
        for obj in matches:
            mask = (instances == obj["mask_id"]).astype(np.uint8) * 255
            # Empty masks remain empty in this scene. Only the object appearance
            # falls back to its best visible view; official cropping needs alpha.
            if obj["mask_pixel_counts"][index]:
                Image.fromarray(np.dstack((rgb, mask))).save(view_dir / f"{obj['native_object_id']:04d}.png")
            Image.fromarray(mask).save(view_dir / f"{obj['native_object_id']:04d}_mask.png")
    _json_dump(dest / "matching.json", dict(
        schema="scenegen_inputs_v2", instance_source="gt", matches=matches,
        views=views, view_indices=list(inputs.source.view_indices), view_count=len(views),
        missing_appearance_policy="best_visible_view_with_current_view_mask",
        matched_count=len(matches),
        omitted_visible_mask_ids=[obj["mask_id"] for obj in foreground[max_objects:]],
    ))
    return dest
