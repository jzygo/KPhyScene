"""Prepared observations → official 3D-Fixer → shared world-space assets."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from pipeline.artifacts.native import export_objects
from pipeline.contracts import Reconstruction
from pipeline.datasets.single_view import foreground_objects, single_view_camera
from pipeline.runtime.io import _json_dump
from pipeline.runtime.native import run_native


def prepare_input(inputs, dest):
    dest.mkdir(parents=True)
    rgb, = inputs.rgb
    masks, = inputs.instances
    Image.fromarray(rgb).save(dest / "rgb.png")
    np.savez_compressed(dest / "observations.npz", instances=masks,
                        depth=inputs.depth.depth[0].numpy(),
                        intrinsics=inputs.depth.intrinsics[0].numpy(),
                        camera_to_world=single_view_camera(inputs))
    return foreground_objects(inputs)


def run(inputs, context):
    config = context.config.three_d_fixer
    settings = asdict(config)
    dest = context.scene_dir
    _json_dump(dest / "three_d_fixer_config.json", settings)
    with TemporaryDirectory(prefix=".three_d_fixer-", dir=dest) as directory:
        workspace = Path(directory)
        objects = prepare_input(inputs, workspace / "input")
        job = dict(settings=settings, input_dir=str(workspace / "input"),
                   native_dir=str(workspace / "native"), objects=objects,
                   max_objects=context.config.inference.max_objects, seed=context.task.seed,
                   material=not context.config.inference.skip_material_inference,
                   texture_size=context.config.export.texture_size,
                   decimation_target=context.config.export.decimation_target)
        run_native(config, context, Path(__file__).with_name("native.py"), job, workspace)
        result = json.loads((workspace / "native/result.json").read_text())
        records, metadata = export_objects(inputs.source, result["objects"], dest, np.eye(4),
                                           neutral_material=not job["material"],
                                           decimation_target=context.config.export.decimation_target)
    reconstructed = {record["mask_id"] for record in records}
    visible = [obj["mask_id"] for obj in objects]
    matching = dict(schema="three_d_fixer_gt_instances_v1", instance_source="gt",
                    depth_source=inputs.depth.source, visible_mask_ids=visible,
                    matches=[dict(mask_id=record["mask_id"], object_id=record["object_id"])
                             for record in records], matched_count=len(records), reconstructed_count=len(records),
                    ineligible_visible_mask_ids=result["inference"]["skipped_mask_ids"],
                    omitted_visible_mask_ids=result["inference"]["omitted_mask_ids"],
                    unreconstructed_mask_ids=sorted(set(visible) - reconstructed))
    _json_dump(dest / "matching.json", matching)
    report = {**result, "objects": [dict(
        **{key: value for key, value in native.items() if key != "glb"}, world_glb=record["world_glb"])
        for native, record in zip(result["objects"], records)]}
    _json_dump(dest / "three_d_fixer_result.json", report)
    coordinate = dict(method="three_d_fixer_shared_depth_cameras",
                      native_prediction_to_dataset_world=np.eye(4).tolist(), mesh_or_box_fitting=False)
    _json_dump(dest / "coordinate_transform.json", coordinate)
    metadata.update(material_decoded=job["material"], native_inference=result["inference"],
                    instance_matching=matching, coordinate_export=coordinate,
                    comparability_note="Shared depth and cameras condition the official coarse/fine reconstruction; only the model's fine and coarse scale/translation are inverted to recover dataset world coordinates.",
                    inference_timing_scope="Shared depth preparation plus 3D-Fixer subprocess wall time (model loading, official conditioning, coarse/fine structure sampling, SLAT sampling, decoding and native I/O)")
    reconstruction = Reconstruction(
        records, dict(instance_source="gt", pose_source="shared_depth_cameras", view_count=1),
        dict(three_d_fixer=settings["model_dir"], dinov2=settings["dino_checkpoint"]), metadata)
    return reconstruction
