"""HoloScene's normalized object meshes to shared world-space GLB records."""
import json
from pathlib import Path

import numpy as np
import trimesh

from pipeline.artifacts.exporter import _neutral_material_visual, debug_material_color
from pipeline.runtime.io import _json_dump


def export_prediction(input_dir, native_result, dest):
    input_dir, dest = Path(input_dir), Path(dest)
    matching = json.loads((input_dir / "matching.json").read_text())
    transforms = json.loads((input_dir / "transforms.json").read_text())
    center = np.asarray(transforms["scene_center"], dtype=np.float64)
    scale = float(transforms["scene_scale"])
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = center
    coordinate = dict(method="holoscene_normalization_inverse_v1",
                      scene_center=center.tolist(), scene_scale=scale,
                      native_prediction_to_dataset_world=matrix.tolist(),
                      mesh_or_box_fitting=False)
    _json_dump(dest / "coordinate_transform.json", coordinate)

    mesh_dir = Path(native_result["mesh_dir"])
    kind = native_result["mesh_kind"]
    if kind not in {"surface", "completed"}:
        raise ValueError(f"unknown HoloScene mesh kind: {kind}")
    scene, records, missing = trimesh.Scene(), [], []
    for match in matching["matches"]:
        native_id = int(match["native_object_id"])
        if native_id == 0:
            continue
        filename = (f"surface_{int(native_result['epoch'])}_{native_id}.ply" if kind == "surface"
                    else f"coarse_recon_obj_{native_id:03d}.ply")
        path = mesh_dir / filename
        if not path.is_file():
            missing.append(match)
            continue
        mesh = trimesh.load_mesh(path, process=False)
        mesh.vertices = np.asarray(mesh.vertices) * scale + center
        mesh = _neutral_material_visual(mesh, base_color=debug_material_color(match["mask_id"]))
        object_dir = dest / "objects" / str(native_id)
        object_dir.mkdir(parents=True, exist_ok=True)
        world_glb = object_dir / "world.glb"
        mesh.export(world_glb)
        record = dict(mask_id=int(match["mask_id"]), object_id=str(match["object_id"]),
                      category=match["category"], native_object_id=native_id,
                      world_glb=str(world_glb))
        records.append(record)
        _json_dump(object_dir / "metadata.json", dict(
            **record, source_mesh=str(path), material_decoded=False,
            material_source="shared neutral debug material", coordinate_export=coordinate))
        name = f"object_{native_id:03d}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    if records:
        scene.export(dest / "predicted_scene.glb")

    unreconstructed = {int(item["mask_id"]) for item in missing}
    unreconstructed.update(map(int, matching["ineligible_visible_mask_ids"]))
    unreconstructed.update(map(int, matching["omitted_visible_mask_ids"]))
    matching.update(reconstructed_count=len(records),
                    unreconstructed_mask_ids=sorted(unreconstructed),
                    unreconstructed_native_object_ids=[int(item["native_object_id"]) for item in missing])
    _json_dump(dest / "matching.json", matching)
    return records, dict(material_decoded=False, coordinate_export=coordinate,
                         instance_matching=matching, mesh_kind=kind,
                         comparability_note="Prepared GT mask identities are preserved; native normalization is inverted without mesh fitting.")
