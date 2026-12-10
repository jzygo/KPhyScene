"""Shared observation artifacts and reference mesh coordinates."""

from pathlib import Path

import numpy as np
from PIL import Image


def save_observations(work, frames, rgb, instances):
    work = Path(work)
    (work / "selected_rgb").mkdir(parents=True, exist_ok=True)
    (work / "selected_masks").mkdir(parents=True, exist_ok=True)
    selected_rgb = []
    render_frames = []
    for frame, image, ids in zip(frames, rgb, instances, strict=True):
        name = f"view_{int(frame['view_index']):04d}"
        path = work / "selected_rgb" / f"{name}.png"
        Image.fromarray(image).save(path)
        np.save(work / "selected_masks" / f"{name}.npy", ids)
        source = frame["rgb"]
        selected_rgb.append(
            {
                "view_index": frame["view_index"],
                "source": source["path"] if isinstance(source, dict) else source,
                "selected_rgb": str(path),
            }
        )
        camera = dict(frame["camera"])
        selection = dict(camera.get("camera_selection") or {})
        selection.setdefault("visible_foreground_instance_ids", [int(mid) for mid in np.unique(ids) if mid])
        camera["camera_selection"] = selection
        render_frames.append({"view_index": frame["view_index"], "camera": camera})
    return selected_rgb, render_frames


def world_mesh(record, subset):
    """Use the established complete-mesh coordinate contract, including Art poses."""
    from types import SimpleNamespace

    from multi_view_trellisv2_stage2.coordinates import mesh_vertices_world

    return mesh_vertices_world(
        SimpleNamespace(
            scene={}, subset=subset, metadata={"scene_units_in_meters": 1.0}
        ),
        SimpleNamespace(record=record),
    )[:2]
