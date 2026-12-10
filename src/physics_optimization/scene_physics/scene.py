"""Pipeline asset adapters. Both arms share recovery and installation policy."""

from pathlib import Path
import re
from types import SimpleNamespace
import numpy as np
import trimesh
from .geometry import (
    WORLD_FROM_GLB,
    architecture_planes,
    load_mesh,
    read_json,
    simplify_collision_mesh,
)
from .placement import identity_pose


def source_manifest(directory, summary, roots=()):
    candidates = [directory / "input" / directory.name / "scene_result.json"]
    candidates += [Path(root) / directory.name / "scene_result.json" for root in roots]
    for row in summary.get("selected_rgb", []):
        source = Path(row.get("source", ""))
        if len(source.parents) >= 3:
            candidates.append(source.parents[2] / "scene_result.json")
    for path in candidates:
        if path.is_file():
            return path, read_json(path)
    index = directory / "input_scene_index.json"
    if index.exists():
        for row in read_json(index).get("scenes", []):
            if row["scene_id"] == directory.name:
                path = Path(row["path"]) / "scene_result.json"
                if path.exists():
                    return path, read_json(path)
    raise FileNotFoundError(
        f"{directory}: cannot locate source scene_result.json; use --scene-root"
    )


def object_path(directory, record):
    old = Path(record["world_glb"])
    local = directory / "objects" / old.parent.name / old.name
    if local.is_file():
        return local
    if old.is_file():
        return old
    raise FileNotFoundError(local)


def recovered_records(directory, summary, manifest):
    """Recover only already-generated assets removed by the pipeline filter."""
    meta = {int(o["mask_id"]): o for o in manifest["objects"]}
    kept = {int(o["mask_id"]) for o in summary["objects"]}
    removed = summary.get("output_filter", {}).get(
        "removed_mask_ids", summary.get("boundary_filtered_mask_ids", [])
    )
    matching = directory / "matching.json"
    predictions = (
        {
            int(x["mask_id"]): int(x["prediction_id"])
            for x in read_json(matching).get("matches", [])
        }
        if matching.exists()
        else {}
    )
    result = []
    for mid in sorted(set(map(int, removed)) - kept):
        paths = list(
            (directory / "objects").glob(f"object_{mid:05d}_*/object_world.glb")
        )
        if mid in predictions:
            paths += list(
                (directory / "objects" / f"pred_{predictions[mid]:04d}").glob(
                    "world.glb"
                )
            )
        paths = list(dict.fromkeys(paths))
        if len(paths) != 1:
            raise FileNotFoundError(
                f"{directory}: cannot uniquely recover generated object {mid}: {paths}"
            )
        row = meta.get(mid, {})
        result.append(
            dict(
                mask_id=mid,
                object_id=row.get("object_id", f"object_{mid}"),
                category=row.get("category", "unknown"),
                world_glb=str(paths[0]),
                auxiliary=True,
            )
        )
    return result


def load(directory, roots=()):
    directory = Path(directory)
    summary = read_json(directory / "summary.json")
    if not summary.get("objects"):
        raise ValueError(f"No retained foreground objects: {directory}")
    source, manifest = source_manifest(directory, summary, roots)
    observations = read_json(directory / "render_manifest.json")
    alignment = (
        read_json(directory / "alignment.json")
        if (directory / "alignment.json").exists()
        else {"status": "disabled"}
    )
    if alignment.get("status") not in ("complete", "disabled"):
        raise ValueError(f"Incomplete source alignment: {directory}")
    matrix = np.asarray(alignment.get("predicted_world_to_gt_world", np.eye(4)))
    records = [dict(r, auxiliary=False) for r in summary["objects"]]
    n = len(records)
    records += recovered_records(directory, summary, manifest)
    meshes = []
    for i, row in enumerate(records):
        path = object_path(directory, row)
        # Kept GLBs were aligned in place. Filtered assets were preserved raw.
        full = load_mesh(path, matrix if i >= n else None)
        row.update(source_glb=str(path), full_bounds=full.bounds.tolist())
        coarse = simplify_collision_mesh(full)
        meshes.append(
            dict(vertices=np.asarray(coarse.vertices), faces=np.asarray(coarse.faces))
        )
    length = float(
        np.median(
            [np.linalg.norm(np.diff(r["full_bounds"], axis=0)) for r in records[:n]]
        )
    )
    backgrounds = [
        load_mesh(
            o["model"]["path"],
            WORLD_FROM_GLB @ np.asarray(o.get("world_from_model", np.eye(4))),
        )
        for o in manifest["objects"]
        if o.get("is_background")
    ]
    if not backgrounds:
        room = Path((manifest.get("source") or {}).get("mesh_room", ""))
        names = {
            Path(o["model"]["path"]).name for o in manifest["objects"] if "model" in o
        }
        paths = [
            p
            for p in sorted(room.glob("*.glb"))
            if p.name not in names and not re.search(r"_\d+\.glb$", p.name)
        ]
        backgrounds = [load_mesh(p, WORLD_FROM_GLB) for p in paths]
    if not backgrounds:
        raise ValueError(f"No known static room architecture: {source}")
    architecture = trimesh.util.concatenate(backgrounds)
    wall_file = (
        source.parents[2]
        / "objects_relationship"
        / "scenes"
        / directory.name
        / "scene.json"
    )
    wall_ids = (
        [
            int(o["mask_id"])
            for o in read_json(wall_file)["objects"]
            if o.get("parent_id") == "wall"
        ]
        if wall_file.exists()
        else []
    )
    return dict(
        directory=str(directory),
        scene_id=directory.name,
        subset=summary.get("subset", observations.get("subset", "gen")),
        records=records,
        evaluated_count=n,
        meshes=meshes,
        length=length,
        architecture=dict(
            vertices=np.asarray(architecture.vertices),
            faces=np.asarray(architecture.faces),
        ),
        frames=observations["frames"],
        manifest=dict(manifest, frames=observations["frames"]),
        alignment=matrix.tolist(),
        wall_ids=wall_ids,
        wall_labels_available=wall_file.exists(),
    )


def inference_scene(data):
    return SimpleNamespace(
        directory=Path(data["directory"]),
        scene_id=data["scene_id"],
        records=data["records"],
        manifest=data["manifest"],
        length=data["length"],
        meshes=[
            trimesh.Trimesh(m["vertices"], m["faces"], process=False)
            for m in data["meshes"]
        ],
    )


def installation_policy(data, forest):
    mounts, removed = [], []
    for i, (row, node) in enumerate(zip(data["records"], forest["nodes"])):
        if node["parent"] in ("wall", "ceiling") and node["status"] == "accepted":
            mounts.append(i)
        elif row["mask_id"] in data["wall_ids"]:
            removed.append(i)
    return dict(
        mounts=mounts,
        removed=removed,
        wall_ids=data["wall_ids"],
        policy="Both arms: accepted D3 wall/ceiling installations kinematic; missed known wall fixtures excluded; filtered generated assets restored",
        exclusion_reference="wall membership only, never reference foreground geometry or poses",
    )


def baseline(data, policy):
    return dict(
        poses=[
            identity_pose((m["vertices"].min(0) + m["vertices"].max(0)) / 2)
            for m in data["meshes"]
        ],
        matrices=[np.eye(4).tolist() for _ in data["meshes"]],
        policy=policy,
    )
