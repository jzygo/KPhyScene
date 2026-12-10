"""Export every official prediction, without GT identities or mask replacement."""
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh

from pipeline.runtime.io import _json_dump as write_json
from pipeline.artifacts.exporter import add_scene
from pipeline.artifacts.alignment import _transform_glb


def read_json(path):
    return json.loads(Path(path).read_text())


def export_scene(meshes, names, path):
    result = trimesh.Scene()
    for mesh, name in zip(meshes, names):
        add_scene(result, mesh if isinstance(mesh, trimesh.Scene) else trimesh.Scene(mesh), prefix=name)
    Path(path).write_bytes(trimesh.exchange.gltf.export_glb(result))


def export_prediction(source, root, dest, material, dataset="single_image"):
    sid = source.scene_id
    dest.mkdir(parents=True, exist_ok=True)
    native_dir = root / "native/reconstruction" / sid
    summary = read_json(native_dir / "inference_summary.json")
    if summary["status"] != "complete":
        raise ValueError(f"incomplete Fire3D reconstruction: {sid}")
    gauge = read_json(root / "coordinates.json")
    native_to_world = np.asarray(gauge["native_prediction_to_dataset_world"])
    write_json(dest / "coordinate_transform.json", gauge)
    decoded = sorted((obj for obj in summary["objects"] if obj["status"] == "decoded"),
                     key=lambda obj: int(obj["object_id"]))
    prior = summary.get("input_audit", {}).get("background_room_box_prior") or {}
    background_id = int(prior.get("background_prediction_index", 0))
    composed = {}
    if material and decoded:
        appearance = read_json(native_dir / "appearance/appearance_summary.json")
        composed = {int(obj["instance_id"]): obj
                    for obj in appearance["composed_world_scene"]["objects"]}
        shutil.copy2(native_dir / "appearance/predicted_textured_world_scene.glb",
                     dest / "predicted_scene.glb")
        if not np.allclose(native_to_world, np.eye(4), atol=1e-12):
            _transform_glb(dest / "predicted_scene.glb", native_to_world)
    records, meshes, names = [], [], []
    for obj in decoded:
        pid = int(obj["object_id"])
        name = f"pred_{pid:04d}"
        folder = dest / "objects" / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "world.glb"
        record = dict(prediction_id=pid, object_id=name, is_background=pid == background_id,
                      world_glb=str(path), instance_source="fire3d")
        if material:
            placement = composed[pid]
            matrix = native_to_world @ np.asarray(placement["object_to_world"])
            shutil.copy2(placement["canonical_glb"], path)
            _transform_glb(path, matrix)
            record["object_to_world"] = matrix.tolist()
        else:
            from pipeline.artifacts.exporter import debug_material_color, _neutral_material_visual
            mesh = trimesh.load(obj["world_mesh_path"], force="mesh", process=False)
            mesh.apply_transform(native_to_world)
            mesh = _neutral_material_visual(mesh, base_color=debug_material_color(pid))
            mesh.export(path)
            meshes.append(mesh)
            names.append(name)
        write_json(folder / "metadata.json", record)
        records.append(record)
    if not material or not decoded:
        export_scene(meshes, names, dest / "predicted_scene.glb")
    write_json(dest / "predictions.json", dict(instance_source="fire3d", objects=records))
    # Keep small diagnostic metadata after the native workspace is cleaned.
    write_json(dest / "fire3d_native_summary.json", dict(
        status=summary["status"], input_audit=summary.get("input_audit"),
        num_expected_objects=summary.get("num_expected_objects"),
        prediction_ids=[obj["prediction_id"] for obj in records]))
    return records, dict(material_decoded=material, coordinate_export=gauge,
                         comparability_note="Official predicted instances; GT matching happens only after scene alignment.")
