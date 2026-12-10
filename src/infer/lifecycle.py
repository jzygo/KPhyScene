"""Small geometry records and dependency-aware disposal of generated assets.

Only files inside a scene's artifacts directory are ever removed. Source data
and checkpoints are references, never cleanup targets. A completed scene is a
terminal presentation artifact: reruns validate and skip it after disposal.
"""

import os
import shutil
from pathlib import Path

import numpy as np

from .io import read_json, write_json

TEXT_SUFFIXES = {
    ".json",
    ".jsonl",
    ".tsv",
    ".txt",
    ".csv",
    ".md",
    ".yaml",
    ".yml",
}


def bounds(points):
    points = np.asarray(points)
    return [points.min(0).tolist(), points.max(0).tolist()] if len(points) else None


def transform(points, matrix):
    matrix = np.asarray(matrix)
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def record_geometry(scene_dir, stage, records):
    path = Path(scene_dir) / "artifacts/geometry.json"
    document = (
        read_json(path)
        if path.exists()
        else {
            "contract": "world metres, right-handed +Z; bounds are axis-aligned",
            "objects": {},
        }
    )
    for mid, value in records.items():
        document["objects"].setdefault(str(mid), {})[stage] = value
    write_json(path, document)


def record_observations(scene_dir, sample):
    records = {}
    for obj in sample.objects:
        records[int(obj.mask_id)] = {
            "object_id": obj.object_id,
            "category": obj.category,
            "predicted_center_world_m": transform(
                np.asarray(obj.predicted_center_da3)[None], sample.world_from_first
            )[0].tolist(),
            "observed_points_bounds_world_m": bounds(
                transform(np.asarray(obj.partial_da3), sample.world_from_first)
            ),
            "partial_scale": float(obj.partial_scale),
        }
    record_geometry(scene_dir, "dtt", records)


def record_coarse(scene_dir, objects):
    record_geometry(
        scene_dir,
        "stage1",
        {
            int(obj.mask_id): {
                "object_to_world": np.asarray(obj.object_to_world).tolist(),
                "bounds_world_m": bounds(
                    transform(
                        np.asarray(obj.generated_stage1_local), obj.object_to_world
                    )
                ),
                "bounds_source": "occupied coarse voxel centres",
                "stage2_support_tokens": len(obj.stage2_coords),
            }
            for obj in objects
        },
    )


def record_shape(scene_dir, objects):
    record_geometry(
        scene_dir,
        "stage2",
        {
            int(obj.mask_id): {
                "object_to_world": np.asarray(obj.object_to_world).tolist(),
                "shape_tokens": len(obj.shape_coords),
                "sparse_coordinate_bounds": bounds(np.asarray(obj.shape_coords)),
            }
            for obj in objects
        },
    )


def record_surface(scene_dir, obj, vertices, faces):
    value = {
        "object_to_world": np.asarray(obj.object_to_world).tolist(),
        "bounds_world_m": bounds(vertices),
        "vertices": len(vertices),
        "triangles": len(faces),
        "bounds_source": "complete decoded Stage2 shape, before Stage3 material export/decimation",
    }
    record_geometry(scene_dir, "decoded_surface", {int(obj.mask_id): value})


def backfill_reconstruction(scene_dir):
    """Record existing complete geometry before releasing pre-policy assets."""
    scene_dir = Path(scene_dir)
    root = scene_dir / "artifacts/reconstruction"
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        return
    summary = read_json(summary_path)
    geometry_path = scene_dir / "artifacts/geometry.json"
    existing = read_json(geometry_path)["objects"] if geometry_path.exists() else {}
    source = read_json(root / "source_scene.json")
    truth = {int(r["mask_id"]): r for r in source["objects"]}
    records = {}
    for obj in summary["objects"]:
        mid = int(obj["mask_id"])
        old = existing.get(str(mid), {})
        metadata_path = Path(obj["directory"]) / "transform.json"
        metadata = read_json(metadata_path) if metadata_path.exists() else {}
        entry = {
            **old.get("reconstruction", {}),
            "object_id": obj["object_id"],
            "category": obj.get("category"),
            "object_to_world": obj["object_to_world"],
            "source_bbox_9dof": truth[mid].get("bbox_9dof_dataset_z_up"),
            "material_source": obj.get("material_source"),
            "transform_metadata": metadata,
        }
        mesh_path = Path(obj["complete_mesh"])
        if (
            "decoded_surface" not in old
            and "bounds_world_m" not in entry
            and mesh_path.is_file()
        ):
            with np.load(mesh_path) as mesh:
                entry.update(
                    bounds_world_m=bounds(mesh["vertices"]),
                    vertices=len(mesh["vertices"]),
                    triangles=len(mesh["faces"]),
                )
        records[mid] = entry
    record_geometry(scene_dir, "reconstruction", records)


def record_physics(scene_dir, data, jobs, physical, trajectories):
    """Write exact exported-surface AABBs for every tested placement/settle arm."""
    from io import BytesIO

    from scene_physics.geometry import load_mesh
    from scipy.spatial.transform import Rotation

    # Each compressed trajectory covers every object. Decompress once per
    # candidate instead of once per candidate * object.
    rest_states = {}
    for name, blob in trajectories.items():
        with np.load(BytesIO(blob)) as tr:
            t = int(np.argmin(abs(tr["times"] - 5.0)))
            rest_states[name] = (tr["positions"][t], tr["quaternions_wxyz"][t])
    rows = []
    for i, record in enumerate(data["records"]):
        mesh = load_mesh(record["source_glb"])
        vertices = np.asarray(mesh.vertices)
        stages = {}
        for name, job in jobs.items():
            matrix = np.asarray(job["matrices"][i])
            stages[name] = {
                "pose": job["poses"][i],
                "delta_world": matrix.tolist(),
                "bounds_world_m": bounds(transform(vertices, matrix)),
                "excluded": i in job["policy"]["removed"],
            }
            body_rows = physical[name]["objects"]
            body = next((r for r in body_rows if r["index"] == i), None)
            if body is not None:
                stages[name]["stability"] = {
                    k: body[k]
                    for k in ("stable", "fallen", "anchored", "max_drift_over_length")
                    if k in body
                }
                slot = next(j for j, r in enumerate(body_rows) if r["index"] == i)
                p, q = (values[slot] for values in rest_states[name])
                rot = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
                coarse = data["meshes"][i]["vertices"]
                center = (coarse.min(0) + coarse.max(0)) / 2
                rested = (
                    (vertices - center) * job["poses"][i]["scale_xyz"]
                ) @ rot.T + p
                stages[name]["rest_5s"] = {
                    "position_world_m": p.tolist(),
                    "quaternion_wxyz": q.tolist(),
                    "bounds_world_m": bounds(rested),
                }
        rows.append(
            {
                "mask_id": record["mask_id"],
                "category": record["category"],
                "input_bounds_world_m": record["full_bounds"],
                "stages": stages,
            }
        )
    write_json(
        Path(scene_dir) / "artifacts/physics/object_states.json",
        {
            "bounds_source": "exported PBR surface vertices; exact for each stored affine",
            "objects": rows,
        },
    )


def _remove(work, paths):
    """Delete explicit generated paths, without following directory symlinks."""
    removed = 0
    released = 0
    work = Path(work)
    for path in paths:
        path = Path(path)
        if not path.is_relative_to(work) or not path.parent.resolve().is_relative_to(
            work.resolve()
        ):
            raise ValueError(f"Cleanup target outside scene artifacts: {path}")
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or path.is_file():
            released += path.lstat().st_size
            removed += 1
            path.unlink()
        elif path.is_dir():
            for directory, folders, files in os.walk(path, followlinks=False):
                for filename in files:
                    item = Path(directory) / filename
                    released += item.lstat().st_size
                    removed += 1
                for folder in folders:
                    item = Path(directory) / folder
                    if item.is_symlink():
                        removed += 1
                        released += item.lstat().st_size
            shutil.rmtree(path)
    return removed, released


def _receipt(work, stage, removed, released):
    path = work / "cleanup.json"
    document = (
        read_json(path)
        if path.exists()
        else {"policy": "results and necessary text only", "stages": {}}
    )
    old = document["stages"].get(stage, {})
    document["stages"][stage] = {
        "removed_files": old.get("removed_files", 0) + removed,
        "released_bytes": old.get("released_bytes", 0) + released,
    }
    write_json(path, document)


def after_stage(scene_dir, stage):
    work = Path(scene_dir) / "artifacts"
    targets = []
    if stage == "reconstruct":
        backfill_reconstruction(scene_dir)
        targets = [work / "reconstruction/predicted_scene.glb"]
    elif stage == "joints":
        summary = read_json(work / "reconstruction/summary.json")
        # Each decoder index commits only after every object has been saved.
        payload = read_json(work / "run.json")
        for variant in payload["config"]["joints"]:
            index = read_json(work / "joints" / variant / "index.json")
            expected = {str(o["mask_id"]) for o in summary["objects"]}
            if (set(index["objects"]) != expected
                    or (summary.get("reference_geometry")
                        and set(index["ground_truth"]["objects"]) != expected)):
                raise ValueError(
                    "Joint decoder output set is incomplete; keep input surfaces"
                )
        backfill_reconstruction(scene_dir)
        targets = [Path(o["complete_mesh"]) for o in summary["objects"]]
    elif stage == "physics":
        if not (work / "physics/object_states.json").is_file():
            raise ValueError("Save physics object states before deleting trajectories")
        targets = [
            work / "physics/work",
            *list((work / "physics").glob("cache.sqlite3*")),
            *list((work / "physics").glob("*_trajectory.npz")),
            *list((work / "physics").glob("*.gif")),
        ]
    removed, released = _remove(work, targets)
    _receipt(work, stage, removed, released)


def finalize(config, selection, scene_dir):
    """All requested presentations must pass validation before terminal cleanup."""
    from .validation import validate_scene

    scene_dir = Path(scene_dir)
    work = scene_dir / "artifacts"
    validate_scene(config, scene_dir)
    if (
        not (work / "geometry.json").is_file()
        or (config.optimize_physics and not (work / "physics/object_states.json").is_file())
    ):
        raise ValueError("Required geometry/physics text records missing; keep assets")
    # Compact the source into just the selected views and original references.
    source_path = work / "reconstruction/source_scene.json"
    if source_path.is_file():
        source = read_json(source_path)
        summary = read_json(work / "reconstruction/summary.json")
        frames = {int(frame["view_index"]): frame for frame in source["frames"]}
        write_json(
            work / "scene.json",
            {
                "scene_id": selection["scene_id"],
                "subset": selection["subset"],
                "original_directory": source["_dtt_root"],
                "source": source.get("source"),
                "frames": [frames[index] for index in summary["view_indices"]],
            },
        )
    relations_path = work / "physics/relations/relations.json"
    if relations_path.exists():
        forest = read_json(relations_path)
        write_json(
            work / "physics/relations.json",
            {
                k: forest[k]
                for k in (
                    "scene_id",
                    "oracle",
                    "distance",
                    "thresholds",
                    "unresolved_count",
                )
                if k in forest
            }
            | {
                "nodes": [
                    {
                        k: n[k]
                        for k in (
                            "index",
                            "mask_id",
                            "object_id",
                            "parent",
                            "relation",
                            "confidence",
                            "status",
                        )
                        if k in n
                    }
                    for n in forest["nodes"]
                ]
            },
        )
    receipt_path = work / "cleanup.json"
    pending = (
        read_json(receipt_path)
        if receipt_path.exists()
        else {"policy": "results and necessary text only", "stages": {}}
    )
    pending["finalizing"] = True
    write_json(receipt_path, pending)
    targets = [
        work / "reconstruction/source_cache",
        work / "reconstruction/observation_cache",
        work / "reconstruction/selected_rgb",
        work / "reconstruction/selected_masks",
        work / "visualization/assets",
        work / "visualization/material_cache",
        work / "visualization/frames",
        work / "visualization/request.json",
        work / "physics/relations",
        work / "logs",
        source_path,
    ]
    removed, released = _remove(work, targets)
    # Final artifacts contain no meshes, images, archives or database blobs.
    remaining = [
        p
        for p in work.rglob("*")
        if p.is_symlink() or (p.is_file() and p.suffix not in TEXT_SUFFIXES)
    ]
    count, size = _remove(work, remaining)
    removed += count
    released += size
    for directory in sorted(
        [p for p in work.rglob("*") if p.is_dir()],
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()
    _receipt(work, "final", removed, released)
    report = read_json(work / "cleanup.json")
    report["complete"] = True
    report["finalizing"] = False
    write_json(work / "cleanup.json", report)
