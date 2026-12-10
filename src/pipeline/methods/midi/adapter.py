"""Shared single-view observations to official MIDI and shared scene assets."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pipeline.artifacts.native import export_objects
from pipeline.contracts import Reconstruction
from pipeline.runtime.io import _json_dump
from pipeline.runtime.native import run_native
from .inputs import prepare_input


def run(inputs, context):
    config = context.config.midi
    dest = context.scene_dir
    settings = asdict(config)
    # MIDI meshes are Y-up; shared evaluation/rendering uses Z-up.
    world_from_native = np.array([[1., 0, 0, 0], [0, 0, -1, 0],
                                  [0, 1, 0, 0], [0, 0, 0, 1]])
    _json_dump(dest / "midi_config.json", settings)
    with TemporaryDirectory(prefix=".midi-", dir=dest) as directory:
        workspace = Path(directory)
        input_dir, matches = prepare_input(inputs, workspace / "input",
                                           context.config.inference.max_objects)
        native_dir = workspace / "native"
        job = dict(input_dir=str(input_dir), native_dir=str(native_dir),
                   seed=context.task.seed, settings=settings)
        run_native(config, context, Path(__file__).with_name("native.py"), job, workspace)
        result = json.loads((native_dir / "result.json").read_text())
        by_id = {obj["native_object_id"]: obj for obj in result["objects"]}
        objects = [dict(**match, glb=by_id[match["native_object_id"]]["mesh_path"])
                   for match in matches]
        records, metadata = export_objects(inputs.source, objects, dest, world_from_native,
                                           decimation_target=context.config.export.decimation_target)
        matching = json.loads((input_dir / "matching.json").read_text())
    matching.update(reconstructed_count=len(records),
                    unreconstructed_mask_ids=matching["omitted_visible_mask_ids"])
    _json_dump(dest / "matching.json", matching)
    coordinate = dict(method="midi_y_up_to_dataset_z_up_v1",
                      native_axes="Y_up", world_axes="Z_up",
                      native_prediction_to_dataset_world=world_from_native.tolist(),
                      mesh_or_box_fitting=False)
    _json_dump(dest / "coordinate_transform.json", coordinate)
    metadata.update(
        instance_matching=matching, coordinate_export=coordinate, material_decoded=False,
        native_coordinate_gauge="midi_generated_scene",
        inference_timing_scope="MIDI subprocess wall time (model loading, official sampling, progressive decoding, smoothing, marching cubes and native I/O)",
        comparability_note="GT instance identities follow sorted native labels; generated object poses receive a fixed Y-up to Z-up basis conversion before shared scene alignment.")
    _json_dump(dest / "midi_result.json", {key: value for key, value in result.items()
                                        if key not in {"objects", "scene_glb"}})
    return Reconstruction(
        records, dict(instance_source="gt", pose_source="midi_generated_scene",
                      view_count=1, material_decoded=False),
        dict(midi=config.weights), metadata)
