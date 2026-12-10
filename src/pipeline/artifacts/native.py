"""Export native object GLBs through the shared identity/material contract."""
from pathlib import Path

import numpy as np
import trimesh

from pipeline.artifacts.exporter import add_scene, debug_material_color, _neutral_material_visual
from pipeline.datasets.scene import write_scene_index
from pipeline.runtime.io import _json_dump


def export_objects(source, native_objects, dest, world_from_native, neutral_material=True,
                   *, decimation_target=None):
    dest = Path(dest)
    matrix = np.asarray(world_from_native, dtype=np.float64)
    combined = trimesh.Scene()
    records = []
    for obj in native_objects:
        mask_id = int(obj["mask_id"])
        scene = trimesh.load(obj["glb"], force="scene", process=False)
        if neutral_material:
            # Use the same quadric decimator as ours, before assigning the
            # shared material. Graph nodes retain the native layout transforms.
            total_faces = sum(len(mesh.faces) for mesh in scene.geometry.values())
            if decimation_target is not None and total_faces > decimation_target:
                scene.geometry.update({name: mesh.simplify_quadric_decimation(
                    face_count=max(1, int(decimation_target * len(mesh.faces) / total_faces)))
                    for name, mesh in scene.geometry.items()})
            scene.geometry.update({name: _neutral_material_visual(
                mesh, base_color=debug_material_color(mask_id))
                for name, mesh in scene.geometry.items()})
        scene.apply_transform(matrix)
        directory = dest / "objects" / f"{mask_id:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / "world.glb"
        scene.export(output)
        transform = {key: value for key, value in obj.items() if key != "glb"}
        transform["world_from_native"] = matrix.tolist()
        if decimation_target is not None:
            transform["decimation_target"] = int(decimation_target)
        _json_dump(directory / "transform.json", transform)
        records.append(dict(mask_id=mask_id, object_id=str(obj["object_id"]),
                            category=obj.get("category", ""), world_glb=str(output),
                            transform_json=str(directory / "transform.json")))
        add_scene(combined, scene, prefix=f"object_{mask_id:04d}")
    if records:
        combined.export(dest / "predicted_scene.glb")
    write_scene_index(source, dest / "input_scene_index.json")
    # Visibility is recorded by each method; the registry supplies GT identities.
    reconstructed = {record["mask_id"] for record in records}
    matches = [dict(mask_id=record["mask_id"], object_id=record["object_id"])
               for record in records]
    _json_dump(dest / "matching.json", dict(instance_source="gt", matched_count=len(matches),
               matches=matches, reconstructed_mask_ids=sorted(reconstructed)))
    return records, dict(matching=str(dest / "matching.json"), reconstructed_mask_ids=sorted(reconstructed),
                         decimation_target=decimation_target)
