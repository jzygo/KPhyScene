"""Shared image observations → official SceneGen → shared object artifacts."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pipeline.artifacts.native import export_objects
from pipeline.contracts import Reconstruction
from pipeline.runtime.io import _json_dump
from pipeline.runtime.native import run_native
from .inputs import prepare_input


def calibration_rotation(sample, records, predicted, target):
    obj = next(obj.record for obj in sample.objects
               if int(obj.mask_id) == int(records[0]["mask_id"]))
    pose = obj.get("world_from_canonical_model_dataset_z_up") if sample.subset == "art" else None
    bbox = obj.get("bbox_9dof_dataset_z_up")
    if pose is not None or bbox is not None:
        if pose is not None:
            desired = np.asarray(pose, dtype=np.float64)[:3, :3]
            desired = desired / np.linalg.norm(desired, axis=0)
        else:
            desired = Rotation.from_euler("ZYX", np.asarray(bbox)[6:9]).as_matrix()
        scene = trimesh.load(records[0]["world_glb"], force="scene", process=False)
        matrix, _ = scene.graph[scene.graph.nodes_geometry[0]]
        current = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
        basis = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
        return desired @ (current @ basis.T).T
    from pipeline.evaluation.metrics import _surface
    p = _surface(predicted[0], 1024, np.random.default_rng(0))[0]
    q = _surface(target[0], 1024, np.random.default_rng(1))[0]
    p = (p - predicted[0].bounds.mean(axis=0)) / predicted[0].extents.max()
    q = (q - target[0].bounds.mean(axis=0)) / target[0].extents.max()
    pt, qt = cKDTree(p), cKDTree(q)
    rotations = Rotation.from_euler("z", np.arange(-180, 180, 5), degrees=True).as_matrix()
    costs = [.5 * (qt.query(p @ r.T)[0].mean() + pt.query(q @ r)[0].mean()) for r in rotations]
    return rotations[int(np.argmin(costs))]


def calibrate_scene(sample, records, dest):
    from pipeline.evaluation.metrics import load_evaluation_geometry
    predicted, target, _ = load_evaluation_geometry(sample, records)
    matrix = np.eye(4)
    matrix[:3, :3] = calibration_rotation(sample, records, predicted, target)
    for path in [Path(dest) / "predicted_scene.glb", *(Path(r["world_glb"]) for r in records)]:
        scene = trimesh.load(path, force="scene", process=False)
        scene.apply_transform(matrix)
        scene.export(path)
    for record in records:
        path = Path(record["transform_json"])
        transform = json.loads(path.read_text())
        transform["world_from_native"] = (matrix @ np.asarray(transform["world_from_native"])).tolist()
        path.write_text(json.dumps(transform, indent=2) + "\n")
    path = Path(dest) / "coordinate_transform.json"
    coordinate = json.loads(path.read_text())
    coordinate["native_prediction_to_dataset_world"] = (
        matrix @ np.asarray(coordinate["native_prediction_to_dataset_world"])).tolist()
    path.write_text(json.dumps(coordinate, indent=2) + "\n")
    return coordinate


def run(inputs, context):
    config = context.config.scenegen
    settings = asdict(config)
    dest = context.scene_dir
    # run_scene anchors the scene in the first restored asset's Y-up GLB frame.
    world_from_native = np.array([[1., 0, 0, 0], [0, 0, -1, 0],
                                  [0, 1, 0, 0], [0, 0, 0, 1]])
    _json_dump(dest / "scenegen_config.json", settings)
    with TemporaryDirectory(prefix=".scenegen-", dir=dest) as directory:
        workspace = Path(directory)
        input_dir = prepare_input(inputs, workspace / "input", context.config.inference.max_objects)
        native_dir = workspace / "native"
        job = dict(input_dir=str(input_dir), native_dir=str(native_dir),
                   seed=context.task.seed, settings=settings)
        run_native(config, context, Path(__file__).with_name("native.py"), job, workspace,
                   python_paths=(settings["dino_source"],))
        result = json.loads((native_dir / "result.json").read_text())
        matching = json.loads((input_dir / "matching.json").read_text())
        predictions = {obj["native_object_id"]: obj for obj in result["objects"]}
        objects = [dict(match, glb=predictions[match["native_object_id"]]["mesh_path"])
                   for match in matching["matches"]]
        records, metadata = export_objects(inputs.source, objects, dest, world_from_native,
                                           decimation_target=context.config.export.decimation_target)
    matching.update(reconstructed_count=len(records),
                    unreconstructed_mask_ids=matching["omitted_visible_mask_ids"])
    _json_dump(dest / "matching.json", matching)
    coordinate = dict(method="scenegen_first_restored_asset_gauge",
                      native_prediction_to_dataset_world=world_from_native.tolist(),
                      native_axes="Y_up", world_axes="Z_up",
                      mesh_or_box_fitting=False)
    _json_dump(dest / "coordinate_transform.json", coordinate)
    _json_dump(dest / "scenegen_result.json", {key: value for key, value in result.items()
                                               if key not in {"objects", "scene_glb"}})
    metadata.update(
        instance_matching=matching, material_decoded=False, coordinate_export=coordinate,
        native_coordinate_gauge="official normalized scene relative to the first input asset",
        query_mask_id=matching["matches"][result["query_native_object_id"]]["mask_id"],
        anchor_mask_id=matching["matches"][0]["mask_id"],
        comparability_note="SceneGen predicts layout using the query with the largest total mask area across input views, then anchors the normalized scene to the first restored input asset; global scale and translation use the shared optional evaluation alignment.",
        inference_timing_scope="SceneGen subprocess wall time (includes model loading, official conditioning, layout prediction, sampling, mesh decoding and native I/O)",
    )
    return Reconstruction(
        records, dict(instance_source="gt", pose_source="scenegen_first_restored_asset",
                      view_count=matching["view_count"], material_decoded=False),
        dict(scenegen=settings["checkpoint"], scenegen_dino=settings["dino_checkpoint"]), metadata,
    )
