"""Prepare PBR assets and a renderer-neutral request from completed stages."""

import os
import subprocess
from pathlib import Path

import numpy as np
import trimesh

from ..io import read_json, signature, write_json
from .assemble import assemble
from .motion import endpoints


def _source_transform(record, subset):
    from multi_view_trellisv2_stage1.geometry import Y_UP_TO_Z_UP
    from multi_view_trellisv2_stage2.coordinates import _needs_axis_conversion

    matrix = np.asarray(
        record.get(
            "world_from_canonical_model_dataset_z_up",
            record.get("world_from_model", np.eye(4)),
        )
    )
    if _needs_axis_conversion(record, subset=subset, coordinate_system=""):
        matrix = np.asarray(Y_UP_TO_Z_UP) @ matrix
    return matrix


def run(config, scene_dir, gpu):
    scene_dir = Path(scene_dir)
    root = scene_dir / "artifacts/visualization"
    root.mkdir(parents=True, exist_ok=True)
    reconstruction = read_json(scene_dir / "artifacts/reconstruction/summary.json")
    source = read_json(scene_dir / "artifacts/reconstruction/source_scene.json")
    references = config.infer_joints and reconstruction.get("reference_geometry")
    gt = read_json(scene_dir / "artifacts/ground_truth/index.json") if references else {}
    joints = {
        key: read_json(scene_dir / "artifacts/joints" / key / "index.json")
        for key in (config.joints if config.infer_joints else ())
    }
    if config.optimize_physics:
        physics = read_json(scene_dir / "artifacts/physics/result.json")
        transforms = {int(obj["mask_id"]): obj for obj in physics["objects"]}
        views = physics["views"]
    else:
        from scene_physics.cameras import views as render_views
        from scene_physics.scene import baseline

        from ..physics import prepare_geometry

        data = prepare_geometry(scene_dir, reconstruction)
        initial = baseline(data, {"removed": []})
        views = render_views(data, initial, initial, config.render_size, config.render_views)
        transforms = {int(obj["mask_id"]): {"delta_world": np.eye(4), "excluded": False}
                      for obj in reconstruction["objects"]}
    scene_motion = None
    if references and source["subset"] == "art":
        from multi_view_trellisv2_common.articulation import build_articulation

        native = read_json(source["source"]["scene"])
        dataset = Path(source["source"]["dataset_root"])
        objects = {}
        for obj in native["objects"]:
            obj = dict(obj)
            annotation = (
                read_json(dataset / obj["annotation"]) if obj.get("annotation") else {}
            )
            obj["annotation"] = annotation
            try:
                rig = build_articulation(
                    annotation, obj.get("joint_values") or {}, np.eye(4), max_joints=256
                )
                obj["animation_deltas"] = dict(
                    zip(rig.joint_ids, endpoints(rig.to_dict()).tolist())
                )
            except ValueError:
                obj["animation_deltas"] = {}
            objects[obj["id"]] = obj
        scene_motion = {"objects": objects}
    kept = {mid for mid, info in transforms.items() if not info["excluded"]}
    truth = []
    architecture = []
    for index, surface in enumerate(reconstruction.get("architecture", [])):
        path = root / "assets" / f"architecture_{index:04d}.glb"
        path.parent.mkdir(parents=True, exist_ok=True)
        trimesh.Trimesh(surface["vertices"], surface["faces"], process=False).export(path)
        architecture.append({"asset": str(path), "category": surface["category"]})
    materials = None
    if reconstruction.get("reference_geometry") and not config.no_mat:
        from multi_view_trellisv2_stage3.material_recovery import MaterialAssetCache

        materials = MaterialAssetCache(root / "material_cache")
    for record in source["objects"]:
        mid = int(record["mask_id"])
        bg = record.get("is_background")
        if (not bg and (not references or mid not in kept)) or not record.get("model", {}).get("path"):
            continue
        native_material = not config.no_mat and record.get("art") and record["model"].get("material_usda")
        path = root / "assets" / f"gt_{mid:05d}{'.usdc' if native_material else '.glb'}"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            if config.no_mat:
                from ..sources import world_mesh

                vertices, faces = world_mesh(record, source["subset"])
                trimesh.Trimesh(vertices, faces, process=False).export(path)
            elif native_material:
                from .assets import native_art_asset

                native_art_asset(record, path)
            else:
                restored = materials.prepare(record)
                mesh = trimesh.load(restored.path, force="scene", process=False)
                mesh.apply_transform(_source_transform(record, source["subset"]))
                mesh.export(path)
        row = {"mask_id": mid, "asset": str(path), "category": record.get("category")}
        if bg:
            architecture.append(row)
        else:
            row["rig"] = gt.get(str(mid), {}).get("path")
            row["delta_world"] = np.eye(4).tolist()
            if source["subset"] == "art":
                row.update(
                    object_id=record["object_id"],
                    asset_from_local=record["world_from_model"],
                )
            truth.append(row)
    predicted = [
        {"mask_id": int(obj["mask_id"]), "asset": obj["world_glb"],
         "delta_world": transforms[int(obj["mask_id"])]["delta_world"]}
        for obj in reconstruction["objects"] if int(obj["mask_id"]) in kept
    ]
    variants = {"gt": truth} if truth else {}
    for key, index in joints.items():
        if truth:
            variants[f"gt_decoded_{key}"] = [
                dict(row, rig=index["ground_truth"]["objects"][str(row["mask_id"])],
                     surface=index["ground_truth"]["surfaces"][str(row["mask_id"])], object_id=None)
                for row in truth
            ]
        variants[key] = [
            dict(row, rig=index["objects"][str(row["mask_id"])],
                 surface=index["surfaces"][str(row["mask_id"])]) for row in predicted
        ]
    if not joints:
        variants["reconstruction"] = predicted
    frames = root / "frames"
    request = {
        "scene_id": source.get("scene_id", reconstruction["scene_id"]),
        "variants": variants,
        "architecture": architecture,
        "views": views,
        "frames": str(frames),
        "motion_frames": config.motion_frames if joints else 1,
        "motion_variants": list(joints),
        "prediction_variant": next(iter(joints), "reconstruction"),
        "physics_optimized": config.optimize_physics,
        "render_size": config.render_size,
        "scene_motion": scene_motion,
        "unknown_gt": [k for k, v in gt.items() if v["status"] != "annotated"],
        "blender_samples": config.render_samples,
        "camera_light_power": config.camera_light_power,
        "camera_light_size": config.camera_light_size,
        "lighting": "world_sun_and_camera_area_v1",
        "renderer": "cycles_optix_single_visible_gpu",
        "no_mat": config.no_mat,
    }
    render_identity = signature(
        {
            "request": request,
            "worker": Path(__file__).with_name("blender_worker.py").read_text(encoding="utf-8"),
            "motion": Path(__file__).with_name("motion.py").read_text(encoding="utf-8"),
        }
    )
    marker = root / "render_identity.json"
    previous = read_json(marker).get("signature") if marker.exists() else None
    if frames.exists() and previous != render_identity:
        from ..lifecycle import _remove

        _remove(scene_dir / "artifacts", [frames])
    write_json(marker, {"signature": render_identity, "renderer": request["renderer"]})
    write_json(root / "request.json", request)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    command = [
        config.blender,
        "-b",
        "-t",
        "4",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).with_name("blender_worker.py")),
        "--",
        str(root / "request.json"),
    ]
    with (root / "blender.log").open("w") as log:
        completed = subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        raise RuntimeError(
            f"Blender failed ({completed.returncode}):\n{(root / 'blender.log').read_text()[-3000:]}"
        )
    outputs = assemble(scene_dir, request, reconstruction)
    write_json(
        root / "result.json",
        {
            "status": "complete",
            "files": outputs,
            "views": [view["name"] for view in views],
            "unknown_gt": request["unknown_gt"],
        },
    )
    return outputs
