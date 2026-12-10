"""Scene collision geometry and USD export from inferred surfaces and joints."""

from pathlib import Path

import numpy as np

from pipeline.artifacts.exporter import _nearest_face_attributes, debug_material_color
from pipeline.runtime.io import _safe_name
from .io import read_json, write_json
from .particulate4200 import DECODER_POINTS, ENCODER_POINTS, GLOBAL_POINTS


def _ground(min_xy, max_xy, height, source):
    left, front = min_xy
    right, back = max_xy
    return dict(category="floor", source=source,
                vertices=[[left, front, height], [right, front, height],
                          [right, back, height], [left, back, height]],
                faces=[[0, 1, 2], [0, 2, 3]])


def static_geometry(boxes, records, *, add_floor):
    import trimesh

    surfaces = []
    for box in boxes:
        centre, size = box["center"], box["size"]
        if box["category"] == "floor":
            surfaces.append(_ground(centre[:2] - size[:2] / 2, centre[:2] + size[:2] / 2,
                                    centre[2] + size[2] / 2, "manifest"))
        else:
            mesh = trimesh.creation.box(extents=size)
            mesh.apply_translation(centre)
            surfaces.append(dict(category=box["category"], source="manifest",
                                 vertices=mesh.vertices, faces=mesh.faces))
    if add_floor and not any(surface["category"] == "floor" for surface in surfaces):
        bounds = np.asarray([record["world_bounds"] for record in records])
        low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        padding = max(float(np.linalg.norm(high - low)) / 2, 0.5)
        surfaces.append(_ground(low[:2] - padding, high[:2] + padding, low[2], "reconstruction_bounds"))
    return surfaces


def _placed_joints(joints, origin, linear):
    placed = []
    for joint in joints:
        row = dict(joint, origin=linear @ (np.asarray(joint["origin"]) - origin))
        axis = linear @ joint["axis"]
        row["axis"] = axis / np.linalg.norm(axis)
        if joint["type"] != "revolute":
            if joint["type"] == "cylindrical":
                axis = linear @ joint["translation_axis"]
                row["translation_axis"] = axis / np.linalg.norm(axis)
                key = "translation_range"
            else:
                key = "range"
            for field in (key, f"native_{key}"):
                if field in joint:
                    row[field] = np.asarray(joint[field]) * np.linalg.norm(axis)
        placed.append(row)
    return placed


def finish_scene(captures, reconstruction, work, output, options):
    from .scene_usd import validate_scene, write_object, write_scene

    assets = output / "objects"
    assets.mkdir()
    scene_id = reconstruction["scene_id"]
    joint_index = None
    if options.infer_joints:
        variant = next(iter(options.joints))
        joint_index = read_json(work / "artifacts/joints" / variant / "index.json")
    placements = {}
    if options.optimize_physics:
        physics = read_json(work / "artifacts/physics/result.json")
        placements = {obj["mask_id"]: obj for obj in physics["objects"]}
    transforms, predictions = [], []
    for index, record in enumerate(reconstruction["objects"]):
        name = record["object_id"]
        mid = record["mask_id"]
        placement = placements[mid] if options.optimize_physics else {}
        if placement.get("excluded"):
            continue
        root = Path(record["directory"])
        matrix = np.asarray(record["object_to_world"], dtype=np.float64)
        original_position = matrix[:3, 3]
        delta = np.asarray(placement.get("delta_world", np.eye(4)), dtype=np.float64)
        position = delta[:3, :3] @ original_position + delta[:3, 3]
        asset_to_world = np.eye(4)
        asset_to_world[:3, 3] = position
        with np.load(joint_index["surfaces"][str(mid)] if joint_index else record["complete_mesh"],
                     allow_pickle=False) as mesh:
            vertices, faces = mesh["vertices"], mesh["faces"]
        owners, joints, hierarchy, cutting = np.zeros(len(faces), dtype=np.int32), [], None, None
        if joint_index:
            rig = Path(joint_index["objects"][str(mid)])
            with np.load(rig, allow_pickle=False) as decoded:
                owners = decoded["link_face_ids"]
            metadata = read_json(rig.with_suffix(".json"))
            joints = _placed_joints(metadata["joints"], original_position, delta[:3, :3])
            hierarchy = metadata["native_motion_hierarchy"]
            cutting = metadata["postprocessing"]["cut"]

        attrs = None
        if (root / "pbr.npz").is_file():
            generated = (vertices - original_position) @ np.linalg.inv(matrix[:3, :3]).T
            with np.load(root / "pbr.npz", allow_pickle=False) as pbr:
                attrs = _nearest_face_attributes(generated, faces, pbr["coords"], pbr["attrs"],
                                                 resolution=record["shape_resolution"])
        local = (vertices - original_position) @ delta[:3, :3].T
        asset = assets / f"object_{index + 1:04d}_{_safe_name(name)}.usdc"
        write_object(asset, local, faces, owners, joints, debug_material_color(mid), attrs)
        source = read_json(root / "transform.json")
        asset_rel = asset.relative_to(output).as_posix()
        transforms.append({
            "object_id": name,
            "mask_id": mid,
            "source_mask_id": record["source_mask_id"],
            "category": record["category"],
            "capture": record["capture"],
            "asset": asset_rel,
            "world_from_generated_local": delta @ matrix,
            "world_from_reconstruction_local": matrix,
            "world_from_usd_asset": asset_to_world,
            "predicted_center_first_camera": source["predicted_center_da3"],
            "stage1_partial_scale": source["stage1_partial_scale_da3"],
            "material_source": record["material_source"],
            "world_bounds": np.stack((local.min(axis=0) + position, local.max(axis=0) + position)),
        })
        predictions.append(dict(object_id=name, asset=asset_rel, joints=joints, native_motion_hierarchy=hierarchy,
                                cut=cutting, link_face_counts=np.bincount(owners)))

    architecture = reconstruction["architecture"]
    write_scene(output / "scene.usdc", captures, transforms, architecture)
    validate_scene(output / "scene.usdc", transforms, predictions)
    write_json(output / "transforms.json", {
        "scene_id": scene_id,
        "world_coordinates": "right-handed Z-up, metres",
        "depth_calibration": None,
        "captures": [{"id": c.scene_id, "manifest": c.manifest, "depth_source": c.depth_source,
                      "views": [frame["source_view_index"] for frame in c.frames]} for c in captures],
        "checkpoints": reconstruction["checkpoints"],
        "infer_joints": options.infer_joints,
        "optimize_physics": options.optimize_physics,
        "architecture": [{"category": surface["category"], "source": surface["source"]} for surface in architecture],
        "objects": transforms,
    })
    if joint_index:
        write_json(output / "joints.json", {
            "scene_id": scene_id,
            "checkpoint": joint_index["identity"]["checkpoint"],
            "config": joint_index["identity"]["config"],
            "global_points": GLOBAL_POINTS,
            "encoder_points": ENCODER_POINTS,
            "query_points": DECODER_POINTS,
            "inference_graph_weld_tolerance": 1e-6,
            "strict": True,
            "coordinate_system": "placed object asset local, world-aligned Z-up, metres and radians",
            "hierarchy": "independent motion links",
            "objects": predictions,
        })
