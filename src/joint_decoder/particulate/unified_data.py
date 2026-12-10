"""UnifiedArticulation100K geometry and supervision in Particulate's +Z frame."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .articulation_utils import axis_point_to_plucker


DEFAULT_UNIFIED_ROOT = "/data2/jizy/phys_world_data_2/joint_data/UnifiedArticulation100K"
UNIFIED_TEST_OBJECTS_FILE = (
    Path(__file__).resolve().parents[2]
    / "multi_view_trellisv2_common" / "split" / "UniArti_test_objects.txt"
)
# Delivered object_zero coordinates, matching stage2's shared data/objects.py. In
# particular HY3D has already baked its original Y -> Z conversion into meshes.
SOURCE_UP_AXES = {
    "cached": "+Y", "physxnet": "+Y", "Compat200": "+Z",
    "PartNeXt": "+Z", "hy3d": "+Z", "synthetic_furniture": "+Y",
    "PartNetMobility": "+Z",
}


def source_rotation(source):
    if source not in SOURCE_UP_AXES:
        raise ValueError(f"Unsupported UnifiedArticulation source: {source!r} (ia is excluded)")
    if SOURCE_UP_AXES[source] == "+Y":
        return np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    return np.eye(3)


def read_manifest(root=DEFAULT_UNIFIED_ROOT, sources=None, *, usable_only=True):
    """Use the authored inventory; never train generated mesh replacements."""
    root = Path(root)
    if "gen_mesh" in root.resolve().parts or (sources is not None and "gen_mesh" in sources):
        raise ValueError("gen_mesh is excluded from Particulate training")
    selected = set(SOURCE_UP_AXES) if sources is None else set(sources) - {"ia"}
    unknown = selected - SOURCE_UP_AXES.keys()
    if unknown:
        raise ValueError(f"Unknown unified sources: {sorted(unknown)}")
    with (root / "manifest.jsonl").open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            # gen_mesh retains the original source_dataset (e.g. cached), so
            # source filtering alone cannot identify its replacement meshes.
            annotation_parts = Path(row["annotation"]).parts
            if (row.get("source_dataset") == "gen_mesh" or "gen_mesh" in annotation_parts
                    or str(row.get("asset_id", "")).startswith("generated--")
                    or any(part.startswith("generated--") for part in annotation_parts)):
                continue
            if row["source_dataset"] not in selected:
                continue
            if usable_only and not row.get("usable", row.get("status") == "ready"):
                continue
            yield row


def load_test_object_ids():
    """Read shared source__asset_id test entries, or return None if absent."""
    try:
        lines = UNIFIED_TEST_OBJECTS_FILE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    return {line.strip() for line in lines if line.strip()}


def validation_asset(asset_id, fraction=0.1, seed=93):
    value = hashlib.sha256(f"{seed}:{asset_id}".encode()).digest()
    return int.from_bytes(value[:8], "big") / 2**64 < fraction


def _geometry(annotation, document):
    vertices, faces, owners, offset = [], [], [], 0
    for index, part in enumerate(document.get("parts") or []):
        for visual in part["geometry"]["visual"]:
            if visual.get("path") is None:
                continue
            mesh = trimesh.load_mesh(Path(annotation).parent / visual["path"],
                                     process=False, skip_materials=True)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.to_geometry()
            matrix = np.asarray(visual["mesh_to_object"], dtype=np.float64)
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1])):
                raise ValueError("Invalid mesh_to_object")
            v = np.asarray(mesh.vertices) @ matrix[:3, :3].T + matrix[:3, 3]
            f = np.asarray(mesh.faces, dtype=np.int64)
            if not len(v) or not len(f):
                continue
            if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
                raise ValueError("Invalid source mesh")
            if np.linalg.det(matrix[:3, :3]) < 0:
                f = f[:, [0, 2, 1]]
            vertices.append(v)
            faces.append(f + offset)
            owners.append(np.full(len(f), index, dtype=np.int64))
            offset += len(v)
    if not faces:
        raise ValueError("No triangle geometry")
    mesh = trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False)
    owners = np.concatenate(owners)
    valid = mesh.area_faces > 0
    mesh.update_faces(valid)
    if not len(mesh.faces):
        raise ValueError("No nondegenerate triangles")
    mesh.remove_unreferenced_vertices()
    return mesh, owners[valid]


def load_unified_mesh(annotation):
    """Assemble q=0 once and rotate to +Z; motion annotations are not inputs."""
    document = json.loads(Path(annotation).read_bytes())
    rotation = source_rotation(document["source"]["dataset"])
    mesh, _ = _geometry(annotation, document)
    # source_to_object is provenance: mesh_to_object already contains assembly.
    mesh.vertices = np.asarray(mesh.vertices) @ rotation.T
    return mesh


def _rig(document, face_parts, max_parts):
    """Collapse fixed edges and geometry-free serial frames, retaining forests."""
    groups = [g["group_id"] for g in document.get("rigid_groups") or []]
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Missing or duplicate rigid groups")
    parent = {g: g for g in groups}

    def find(g):
        if parent[g] != g:
            parent[g] = find(parent[g])
        return parent[g]

    edges = document.get("joints")
    if edges is None:
        raise ValueError("Unavailable joints")
    incoming = {}
    joint_ids = set()
    for joint in edges:
        a, b = joint["parent_group"], joint["child_group"]
        if a not in parent or b not in parent or b in incoming:
            raise ValueError("Missing or multiple joint parents")
        if joint["joint_id"] in joint_ids:
            raise ValueError("Duplicate joint ID")
        joint_ids.add(joint["joint_id"])
        incoming[b] = joint
        kind = joint["type"]
        if kind not in {"fixed", "revolute", "prismatic"}:
            raise ValueError(f"Particulate cannot supervise {kind} joints")
        if kind == "fixed":
            parent[find(b)] = find(a)
        else:
            axis = np.asarray(joint.get("axis"), dtype=float)
            bounds = np.asarray(joint.get("range"), dtype=float)
            if (axis.shape != (3,) or not np.isfinite(axis).all()
                    or not np.isclose(np.linalg.norm(axis), 1, atol=1e-3)):
                raise ValueError("Missing or non-unit joint axis")
            # The released loss has no unknown/unbounded range mask.
            if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                    or bounds[1] < bounds[0] or joint.get("unbounded") is True):
                raise ValueError("Training requires known finite motion ranges")
            expected = "radian" if kind == "revolute" else "object_unit"
            if joint.get("range_unit") != expected:
                raise ValueError(f"Expected {expected} range")
            if kind == "revolute":
                pivot = np.asarray(joint.get("pivot"), dtype=float)
                if pivot.shape != (3,) or not np.isfinite(pivot).all():
                    raise ValueError("Missing revolute pivot")
    # Check the original graph before collapsing any nodes.
    for group in groups:
        seen, current = set(), group
        while current in incoming:
            if current in seen:
                raise ValueError("Cyclic rigid-group graph")
            seen.add(current)
            current = incoming[current]["parent_group"]

    parts = document["parts"]
    if any(p.get("rigid_group_id") not in parent for p in parts):
        raise ValueError("Unassigned source part")
    visible = {find(parts[i]["rigid_group_id"]) for i in np.unique(face_parts)}
    bones = list(dict.fromkeys(find(g) for g in groups if find(g) in visible))
    if not bones or len(bones) > max_parts:
        raise ValueError(f"{len(bones)} visible rigid parts exceed capacity {max_parts}")
    bone_index = {g: i for i, g in enumerate(bones)}
    collapsed = {find(j["child_group"]): j for j in edges if j["type"] != "fixed"}
    children = Counter(find(j["parent_group"]) for j in collapsed.values())
    for g in collapsed:
        if g not in visible and children[g] > 1:
            raise ValueError("A moving geometry-free branch cannot be a Particulate part")
    chains, hierarchy = [], []
    for g in bones:
        chain, current = [], g
        while current in collapsed:
            joint = collapsed[current]
            chain.append(joint)
            current = find(joint["parent_group"])
            if current in visible:
                hierarchy.append((bone_index[current], bone_index[g]))
                break
        chain.reverse()
        kinds = [j["type"] for j in chain]
        if len(kinds) != len(set(kinds)):
            raise ValueError("Multiple same-type joints on one visible part")
        if kinds == ["prismatic", "revolute"] and not np.isclose(
                abs(np.dot(chain[0]["axis"], chain[1]["axis"])), 1, atol=1e-3):
            raise ValueError("Noncommuting compound motion is unsupported")
        chains.append(chain)
    part_bones = np.array([bone_index.get(find(p["rigid_group_id"]), -1)
                           for p in parts], dtype=np.int64)
    return part_bones, chains, np.asarray(hierarchy, dtype=np.int64).reshape(-1, 2)


def _sample_values(annotation, document, resting_state_prob):
    values = {}
    resting = np.random.random() < resting_state_prob
    for joint in document["joints"]:
        if joint["type"] == "fixed":
            continue
        values[joint["joint_id"]] = (0.0 if resting or np.random.random() < resting_state_prob
                                     else float(np.random.uniform(*joint["range"])))
    if document["source"]["dataset"] == "synthetic_furniture":
        path = Path(annotation).parent / document["source"]["canonical_annotation"]
        metadata = json.loads(path.read_bytes()).get("metadata", {})
        pending = list(metadata.get("motion_couplings", []))
        resolved = set(values) - {c["follower_joint"] for c in pending}
        while pending:
            ready = [c for c in pending if c["driver_joint"] in resolved]
            if not ready:
                raise ValueError("Cyclic or missing motion coupling driver")
            for coupling in ready:
                follower = coupling["follower_joint"]
                values[follower] = (coupling["multiplier"] * values[coupling["driver_joint"]]
                                    + coupling.get("offset", 0.0))
                resolved.add(follower)
                pending.remove(coupling)
        for constraint in metadata.get("motion_constraints", []):
            if constraint["type"] != "toilet_seat_below_lid":
                raise ValueError(f"Unknown motion constraint: {constraint['type']}")
            seat, lid = constraint["seat_joint"], constraint["lid_joint"]
            values[lid] = max(values[lid], values[seat], 0.0)
            values[seat] = max(values[seat], 0.0)
        for joint in document["joints"]:
            if joint["type"] != "fixed":
                lo, hi = joint["range"]
                if not lo - 1e-8 <= values[joint["joint_id"]] <= hi + 1e-8:
                    raise ValueError("Coupled/constraint pose exceeds joint limits")
    return values


def _group_transforms(document, values):
    incoming = {j["child_group"]: j for j in document["joints"]}
    transforms = {}

    def frame(g):
        if g in transforms:
            return transforms[g]
        joint = incoming.get(g)
        matrix = np.eye(4)
        if joint is not None:
            q = values.get(joint["joint_id"], 0.0)
            if joint["type"] == "revolute":
                r = Rotation.from_rotvec(np.asarray(joint["axis"]) * q).as_matrix()
                pivot = np.asarray(joint["pivot"])
                matrix[:3, :3], matrix[:3, 3] = r, pivot - r @ pivot
            elif joint["type"] == "prismatic":
                matrix[:3, 3] = np.asarray(joint["axis"]) * q
            matrix = frame(joint["parent_group"]) @ matrix
        transforms[g] = matrix
        return matrix

    for group in document["rigid_groups"]:
        frame(group["group_id"])
    return transforms


def load_training_object(annotation, *, max_parts=16, resting_state_prob=0.25):
    """Return posed +Z mesh, rigid labels and current-pose motion supervision."""
    document = json.loads(Path(annotation).read_bytes())
    rotation = source_rotation(document["source"]["dataset"])
    mesh, face_parts = _geometry(annotation, document)
    part_bones, chains, hierarchy = _rig(document, face_parts, max_parts)
    values = _sample_values(annotation, document, resting_state_prob)
    frames = _group_transforms(document, values)
    vertex_parts = np.empty(len(mesh.vertices), dtype=np.int64)
    vertex_parts[mesh.faces.ravel()] = np.repeat(face_parts, 3)
    vertices = np.asarray(mesh.vertices).copy()
    for i, part in enumerate(document["parts"]):
        take = vertex_parts == i
        matrix = frames[part["rigid_group_id"]]
        vertices[take] = vertices[take] @ matrix[:3, :3].T + matrix[:3, 3]
    mesh.vertices = vertices @ rotation.T
    axes = np.zeros((len(chains), 12), dtype=np.float32)
    ranges = np.zeros((len(chains), 4), dtype=np.float32)
    for i, chain in enumerate(chains):
        for joint in chain:
            matrix = frames[joint["parent_group"]]
            axis = rotation @ matrix[:3, :3] @ np.asarray(joint["axis"])
            axis /= np.linalg.norm(axis)
            bounds = np.asarray(joint["range"]) - values[joint["joint_id"]]
            if joint["type"] == "revolute":
                pivot = rotation @ (matrix[:3, :3] @ np.asarray(joint["pivot"]) + matrix[:3, 3])
                axes[i, :6] = axis_point_to_plucker(axis, pivot)
                ranges[i, :2] = bounds
            else:
                axes[i, 6:9] = axis
                ranges[i, 2:] = bounds
    return mesh, part_bones[face_parts], axes, ranges, hierarchy
