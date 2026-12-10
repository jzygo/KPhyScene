"""Adapt source datasets before any method-specific processing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.contracts import MethodInputs, SceneInput
from multi_view_trellisv2_common.scene_io import FrameSource, read_scene_manifest, validate_scene_manifest


def prepare_source(config, task, scene_dir):
    if task.scene_id.startswith("3DFRONT__"):
        from .front3d import prepare_scene
        subset = "3DFRONT"
        root = prepare_scene(config.paths, task.scene_id, scene_dir / "input",
                             seed=task.seed, view_count=task.view_count)
    elif task.scene_id.startswith("art__"):
        from multi_view_trellisv2_common.scene_index import art_render_root
        subset = "art"
        root = art_render_root(config.paths.dataset_root, "test") / task.scene_id.removeprefix("art__")
    else:
        subset = "process"
        root = Path(config.paths.dataset_root).expanduser().resolve() / task.scene_id
    scene = read_scene_manifest(root)
    validate_scene_manifest(scene, root, subset=subset)
    scene["_dtt_root"] = str(root)
    if any(int(frame["view_index"]) != i for i, frame in enumerate(scene["frames"])):
        raise ValueError("Pipeline fixed views require ordered contiguous view_index values")
    selection = None
    if subset == "3DFRONT":
        frames = scene["frames"]
    else:
        from .view_selection import select_scene_views
        selection = select_scene_views(scene, max_views=task.view_count, seed=task.seed,
                                       strategy=task.view_selection, workers=4)
        frames = [scene["frames"][i] for i in selection["view_indices"]]
    return SceneInput(task.scene_id, subset, root, scene, frames, selection)


def prepare_inputs(source, requirements, config, task, device, timer):
    from pipeline.depth.providers import prepare_depth

    reader = FrameSource(source.root)
    modalities = requirements.modalities
    # Predicted depth needs RGB even for a future depth-only method.
    needs_rgb = "rgb" in modalities or ("depth" in modalities and config.inference.depth_source == "da3")
    rgb = np.stack([reader.load_rgb(frame) for frame in source.frames]) if needs_rgb else None
    depth = prepare_depth(source, rgb, config, task.seed, device, timer) if "depth" in modalities else None
    masks = np.stack([reader.load_instance_id(frame) for frame in source.frames]) if "instances" in modalities else None
    return MethodInputs(source, rgb if "rgb" in modalities else None, depth, masks)


def evaluation_sample(source):
    """GT metadata is loaded for scoring/comparisons regardless of model inputs."""
    from depth_to_translation.data import _normalize_background_registry

    registry = _normalize_background_registry(source.scene["objects"])
    masks = np.stack([FrameSource(source.root).load_instance_id(frame) for frame in source.frames])
    distance_unit = source.scene.get("scene", {}).get("distance_unit", "metre")
    if distance_unit == "meter":
        distance_unit = "metre"
    return SimpleNamespace(
        scene_id=source.scene_id, subset=source.subset, scene=source.scene,
        frames=source.frames, view_indices=source.view_indices,
        objects=[SimpleNamespace(mask_id=int(obj["mask_id"]), object_id=str(obj["object_id"]), record=obj)
                 for obj in registry if not obj["is_background"]],
        dtt_sample=SimpleNamespace(metadata={"selected_masks": masks}),
        metadata=dict(scene_units_in_meters=source.scene.get("scene", {}).get("units_in_meters", 1.),
                      distance_unit=distance_unit,
                      source=source.scene.get("source")),
    )


def write_scene_index(source, path):
    """A private single-scene DTT index avoids scans and training-cache writes."""
    from pipeline.runtime.io import _json_dump
    from multi_view_trellisv2_common.scene_index import _manifest_identity
    manifest_size, manifest_mtime_ns = _manifest_identity(source.root, source.subset)
    _json_dump(path, dict(format="depth_to_translation_scene_index_v1", root=str(source.root.parent.resolve()), scenes=[dict(
        scene_id=source.scene_id, subset=source.subset, path=str(source.root.resolve()),
        manifest_size=manifest_size, manifest_mtime_ns=manifest_mtime_ns, frame_count=len(source.scene["frames"]))]))
    return str(path)
