"""Apply the shared boundary policy only after full-scene reconstruction."""
from pathlib import Path
import os
import shutil

import numpy as np
import trimesh

from depth_to_translation.data import filter_boundary_background_mask_ids
from pipeline.artifacts.exporter import add_scene
from pipeline.runtime.io import _json_dump


def filter_scene_outputs(sample, records, scene_dir, *, preserve_filtered_assets=True):
    """Keep inference context intact; filter assets before alignment/scoring."""
    scene_dir = Path(scene_dir)
    masks = np.asarray(sample.dtt_sample.metadata["selected_masks"])
    if masks.ndim != 3 or len(masks) != len(sample.frames):
        raise ValueError("Output filtering requires selected instance masks matching scene views")
    filtered_ids = filter_boundary_background_mask_ids(masks, (obj.mask_id for obj in sample.objects))
    retained = [record for record in records if int(record["mask_id"]) not in filtered_ids]
    removed = [record for record in records if int(record["mask_id"]) in filtered_ids]
    scene_path = scene_dir / "predicted_scene.glb"
    full_path = scene_path
    if removed:
        full_path = scene_dir / "predicted_scene_full.glb" if preserve_filtered_assets else None
        if full_path is not None:
            shutil.copy2(scene_path, full_path)
        scene = trimesh.Scene()
        for record in retained:
            asset = trimesh.load(record["world_glb"], force="scene", process=False)
            add_scene(scene, asset, prefix=f"object_{int(record['mask_id']):05d}")
        # export_glb also supports an empty scene when all outputs were filtered.
        temporary = scene_path.with_name(f".{scene_path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_bytes(trimesh.exchange.gltf.export_glb(scene))
            os.replace(temporary, scene_path)
        finally:
            temporary.unlink(missing_ok=True)
        if not preserve_filtered_assets:
            for record in removed:
                asset = Path(record["world_glb"]).resolve()
                if not asset.is_relative_to(scene_dir.resolve()):
                    raise ValueError(f"filtered asset is outside the scene output: {asset}")
                objects_root = (scene_dir / "objects").resolve()
                if asset.parent != objects_root and asset.parent.is_relative_to(objects_root):
                    shutil.rmtree(asset.parent)
                else:
                    asset.unlink()
    report = {
        "schema_version": 1,
        "policy": "boundary_in_all_visible_selected_views",
        "stage": "after_inference_before_alignment_and_evaluation",
        "boundary_filtered_mask_ids": sorted(filtered_ids),
        "inferred_object_count": len(records),
        "output_object_count": len(retained),
        "removed_object_count": len(removed),
        "inferred_mask_ids": [int(record["mask_id"]) for record in records],
        "retained_mask_ids": [int(record["mask_id"]) for record in retained],
        "removed_mask_ids": [int(record["mask_id"]) for record in removed],
        "full_scene": str(full_path) if full_path is not None else None,
        "filtered_scene": str(scene_path),
    }
    _json_dump(scene_dir / "output_filter.json", report)
    return retained, report
