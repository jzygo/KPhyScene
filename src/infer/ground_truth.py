"""Authored scene motion: native Art labels or original gen URDFs.

Missing annotations remain explicit unknowns. Mesh/rig evaluation occurs in
asset coordinates and the complete world affine is applied afterwards; this
also handles the anisotropic scales of InternScenes assets correctly.
"""

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from multi_view_trellisv2_common.art import _transform, load_object_mesh
from multi_view_trellisv2_common.articulation import build_articulation

from .io import read_json, save_npz, write_json
from .sources import world_mesh


def _origin(element):
    if element is None:
        return np.eye(4)
    rpy = np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
    matrix = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
    matrix[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
    return matrix


def urdf_surface(path):
    tree = ET.parse(path).getroot()
    links = {e.get("name"): e for e in tree.findall("link")}
    incoming = {e.find("child").get("link"): e for e in tree.findall("joint")}
    poses = {}
    visiting = set()

    def pose(name):
        if name in visiting:
            raise ValueError("Cyclic URDF")
        if name not in poses:
            visiting.add(name)
            j = incoming.get(name)
            poses[name] = (
                np.eye(4)
                if j is None
                else pose(j.find("parent").get("link")) @ _origin(j.find("origin"))
            )
            visiting.remove(name)
        return poses[name]

    annotation = {
        "status": "ready",
        "rigid_groups": [{"group_id": n} for n in links],
        "parts": [],
        "joints": [],
    }
    for child, j in incoming.items():
        kind = j.get("type")
        if kind == "continuous":
            kind = "revolute"
        if kind not in {"fixed", "revolute", "prismatic"}:
            raise ValueError(f"Unsupported URDF joint {kind}")
        matrix = pose(child)
        axis = j.find("axis")
        axis = np.fromstring(
            axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" "
        )
        axis = matrix[:3, :3] @ axis
        axis /= max(np.linalg.norm(axis), 1.0e-12)
        row = {
            "joint_id": j.get("name"),
            "type": kind,
            "parent_group": j.find("parent").get("link"),
            "child_group": child,
            "axis": axis.tolist(),
            "pivot": matrix[:3, 3].tolist(),
        }
        limit = j.find("limit")
        if (
            limit is not None
            and limit.get("lower") is not None
            and limit.get("upper") is not None
        ):
            row["range"] = [float(limit.get("lower")), float(limit.get("upper"))]
        if j.get("type") == "continuous":
            row["unbounded"] = True
        annotation["joints"].append(row)
    vertices = []
    faces = []
    parts = []
    offset = 0
    for name, link in links.items():
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            filename = mesh.get("filename").removeprefix("file://")
            p = path.parent / filename
            if not p.is_file():
                raise FileNotFoundError(p)
            m = trimesh.load(p, force="scene", process=False).to_geometry()
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            v = _transform(
                np.asarray(m.vertices) * scale,
                pose(name) @ _origin(visual.find("origin")),
            )
            index = len(annotation["parts"])
            annotation["parts"].append(
                {"part_id": f"visual_{index}", "rigid_group_id": name}
            )
            vertices.append(v)
            faces.append(np.asarray(m.faces) + offset)
            parts.append(np.full(len(m.faces), index, np.int32))
            offset += len(v)
    return (
        np.concatenate(vertices),
        np.concatenate(faces),
        np.concatenate(parts),
        annotation,
    )


def _factory_frame(record):
    path = Path(record["model"]["source_path"])
    script = (
        Path(__file__).resolve().parents[3]
        / "InternScenes/InternScenes/InternScenes_Gen/compose_scene.py"
    )
    spec = importlib.util.spec_from_file_location("infer_gen_composer", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    correction = module.get_transform_from_factory(path.parent.parent.name)
    original = trimesh.load(path, force="scene", process=False)
    shift = np.eye(4)
    shift[:3, 3] = -original.bounding_box.centroid
    from multi_view_trellisv2_stage1.geometry import Y_UP_TO_Z_UP

    return (
        np.asarray(Y_UP_TO_Z_UP)
        @ np.asarray(record["world_from_model"])
        @ correction
        @ shift
        # Source URDF visual OBJ coordinates are native Z-up; the paired
        # whole.glb is exported in glTF Y-up before factory canonicalization.
        @ trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )


def _closest_faces(points, vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(vertices, np.float32)),
        o3d.core.Tensor(np.asarray(faces, np.uint32)),
    )
    out = scene.compute_closest_points(
        o3d.core.Tensor(np.asarray(points, np.float32)), nthreads=4
    )
    return out["primitive_ids"].numpy().astype(np.int64), np.linalg.norm(
        points - out["points"].numpy(), axis=1
    )


def build(record, subset):
    if subset == "art" and (record.get("art") or {}).get("annotation"):
        native = record["art"]
        annotation = read_json(native["annotation"])
        values = native.get("joint_values") or {}
        vertices, faces, _colors = load_object_mesh(record)
        with np.load(native["mesh"]) as data:
            if "fp" in data:
                face_parts = data["fp"]
            elif "face_parts" in data:
                face_parts = data["face_parts"]
            else:
                vp = data["vp"] if "vp" in data else data["vertex_parts"]
                face_parts = vp[faces[:, 0]]
        rig = build_articulation(annotation, values, np.eye(4), max_joints=256)
        return dict(
            vertices=vertices,
            faces=faces,
            face_owner=rig.part_owner[face_parts],
            asset_from_local=np.asarray(record["world_from_model"]),
            **{
                f"rig_{k}": np.asarray(v)
                for k, v in rig.to_dict().items()
                if k not in {"contract", "joint_ids"}
            },
        ), {
            "status": "annotated",
            "source": native["annotation"],
            "joint_ids": rig.joint_ids,
        }
    path = Path(record["model"].get("source_path", "")).with_name("scene.urdf")
    if subset == "gen" and path.is_file():
        v, f, parts, annotation = urdf_surface(path)
        rig = build_articulation(annotation, {}, np.eye(4), max_joints=512)
        world_from_asset = _factory_frame(record)
        # Retain the actual GT surface. URDF geometry supplies only its rigid
        # owners, transferred by closest triangle with an explicit audit gate.
        truth, faces = world_mesh(record, subset)
        ids, distances = _closest_faces(
            truth[faces].mean(1), _transform(v, world_from_asset), f
        )
        length = np.linalg.norm(truth.max(0) - truth.min(0))
        error = float(np.quantile(distances, 0.99))
        if error > max(0.005, 0.02 * length):
            raise ValueError(f"URDF and delivered surface disagree: p99={error:.4g}m")
        return dict(
            vertices=_transform(truth, np.linalg.inv(world_from_asset)),
            faces=faces,
            face_owner=rig.part_owner[parts[ids]],
            asset_from_local=world_from_asset,
            **{
                f"rig_{k}": np.asarray(value)
                for k, value in rig.to_dict().items()
                if k not in {"contract", "joint_ids"}
            },
        ), {
            "status": "annotated",
            "source": str(path),
            "joint_ids": rig.joint_ids,
            "surface_projection_p99_m": error,
        }
    raise LookupError("No authored motion annotation")


def run(reconstruction, scene_dir):
    root = Path(scene_dir) / "artifacts/ground_truth"
    marker = root / "index.json"
    if marker.exists():
        return read_json(marker)
    scene = read_json(Path(scene_dir) / "artifacts/reconstruction/source_scene.json")
    records = {
        int(r["mask_id"]): r for r in scene["objects"] if not r.get("is_background")
    }
    result = {}
    for obj in reconstruction["objects"]:
        mid = int(obj["mask_id"])
        record = records[mid]
        try:
            arrays, info = build(record, scene["subset"])
            path = root / f"object_{mid:05d}.npz"
            save_npz(path, **arrays)
            write_json(
                path.with_suffix(".json"),
                {
                    "mask_id": mid,
                    **info,
                    "asset_from_local": arrays["asset_from_local"],
                    "controllers": {
                        k.removeprefix("rig_"): v
                        for k, v in arrays.items()
                        if k.startswith("rig_")
                    },
                },
            )
            result[str(mid)] = dict(path=str(path), **info)
        except (LookupError, ValueError) as error:
            # Unknown GT is visibly reported, never relabelled a fixed negative.
            result[str(mid)] = {"status": "unavailable", "reason": str(error)}
    write_json(marker, result)
    return result
