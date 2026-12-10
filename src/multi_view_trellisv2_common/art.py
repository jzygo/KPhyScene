"""ArticulateRoom's native data boundary, in metres and Z-up world axes.

The adapter leaves source data untouched. It caches model-local GLBs for the
existing mesh consumers, preserving the source triangle order and applying
articulation before the scene pose. Camera and raster conventions are retained.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Mapping

import numpy as np


ART_CAMERA_AXES = "OpenCV +X right,+Y down,+Z forward"
ART_PIXEL_CENTERS = "col+0.5,row+0.5"
_MESH_CONTRACT = "art_model_local_glb_v2"
_SCENE_GEOMETRY_CONTRACT = "art_scene_geometry_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected an ArticulateRoom JSON object: {path}")
    return value


def _matrix(value: Any) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-6)):
        raise ValueError("ArticulateRoom transform must be a finite homogeneous 4x4 matrix")
    return result


def _transform(vertices: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]


def _motion(joint: Mapping[str, Any], value: Any) -> np.ndarray:
    matrix = np.eye(4)
    kind = joint["type"]
    if kind == "fixed" or not np.any(np.asarray(value)):
        return matrix
    if kind == "floating":
        values = np.asarray(value, dtype=np.float64)
        if values.shape != (7,) or np.linalg.norm(values[3:]) < 1e-12:
            raise ValueError("floating ArticulateRoom joint requires translation and a quaternion")
        x, y, z, w = values[3:] / np.linalg.norm(values[3:])
        matrix[:3, :3] = [
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
        ]
        matrix[:3, 3] = values[:3]
        return matrix
    if kind in {"prismatic", "revolute"}:
        vector = np.asarray(joint["axis"], dtype=np.float64) * float(value)
        if kind == "prismatic":
            matrix[:3, 3] = vector
            return matrix
    elif kind == "ball":
        vector = np.asarray(value, dtype=np.float64)
    else:
        raise ValueError(f"unsupported ArticulateRoom joint type: {kind}")
    angle = np.linalg.norm(vector)
    x, y, z = vector / angle
    skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)
    pivot = np.asarray(joint["pivot"], dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = pivot - rotation @ pivot
    return matrix


def _group_transforms(annotation: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, np.ndarray]:
    joints = annotation.get("joints", ())
    incoming = {joint["child_group"]: joint for joint in joints}
    unknown = set(values) - {joint["joint_id"] for joint in joints}
    if unknown:
        raise ValueError(f"unknown ArticulateRoom joint IDs: {sorted(unknown)}")
    result: dict[str, np.ndarray] = {}
    visiting: set[str] = set()

    def resolve(group: str) -> np.ndarray:
        if group in result:
            return result[group]
        if group in visiting:
            raise ValueError(f"cyclic ArticulateRoom joint graph: {group}")
        visiting.add(group)
        joint = incoming.get(group)
        if joint is None:
            matrix = np.eye(4)
        elif joint.get("parent_group") is None:
            if np.any(np.asarray(values.get(joint["joint_id"], 0.0))):
                raise ValueError(f"controlled joint has no parent: {joint['joint_id']}")
            matrix = np.eye(4)
        else:
            matrix = resolve(joint["parent_group"]) @ _motion(joint, values.get(joint["joint_id"], 0.0))
        visiting.remove(group)
        result[group] = matrix
        return matrix

    for group in annotation.get("rigid_groups", ()):
        resolve(group["group_id"])
    return result


def load_object_mesh(record: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a normalized record's model-local mesh, preserving source indices."""
    model = record["model"]
    native = record.get("art") or {}
    source = Path(native.get("mesh") or model["source_path"])
    with np.load(source, allow_pickle=False) as archive:
        vertices = np.asarray(archive["v"], dtype=np.float64)
        faces = np.asarray(archive["f"], dtype=np.int64)
        colors = np.asarray(archive["colors"]) if "colors" in archive else np.full((len(vertices), 3), 166, np.uint8)
        values = native.get("joint_values") or model.get("joint_values") or {}
        annotation_path = native.get("annotation") or model.get("annotation")
        if values:
            if not annotation_path:
                raise ValueError(f"articulated object has no annotation: {source}")
            annotation = _read(Path(annotation_path))
            groups = _group_transforms(annotation, values)
            owners = archive["vp"] if "vp" in archive else archive.get("vertex_parts")
            if owners is None:
                raise ValueError(f"articulated mesh has no vertex part IDs: {source}")
            vertices = vertices.copy()
            for index, part in enumerate(annotation["parts"]):
                selection = owners == index
                if selection.any():
                    vertices[selection] = _transform(vertices[selection], groups.get(part.get("rigid_group_id"), np.eye(4)))
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.isfinite(vertices).all() or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError(f"invalid ArticulateRoom triangle mesh: {source}")
    if colors.ndim != 2 or colors.shape[0] != len(vertices) or colors.shape[1] not in (3, 4):
        raise ValueError(f"invalid ArticulateRoom vertex colors: {source}")
    # Mirror gen_room/export_usd.py's displayColor exactly: integer values,
    # and floating arrays above one, are divided by 255. The USD renderer
    # connects these numbers directly to linear diffuseColor without an
    # sRGB transfer function. glTF COLOR_0 has the same linear convention.
    if np.issubdtype(colors.dtype, np.integer) or float(colors.max()) > 1:
        colors = colors.astype(np.float32) / 255
    colors = np.clip(colors[:, :3], 0, 1).astype(np.float32)
    if not np.isfinite(colors).all():
        raise ValueError(f"invalid ArticulateRoom vertex colors: {source}")
    return vertices, faces, colors


def load_object_rigid_faces(
    record: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read native faces and the rigid group of each face in source order."""
    native = record.get("art") or {}
    model = record.get("model") or {}
    annotation_path = native.get("annotation") or model.get("annotation")
    mesh_path = native.get("mesh") or model.get("source_path")
    if not annotation_path or not mesh_path:
        return None

    annotation = _read(Path(annotation_path))
    part_groups = [part.get("rigid_group_id") for part in annotation.get("parts") or ()]
    if not part_groups or any(group is None for group in part_groups):
        return None
    parents = {group: group for group in part_groups}
    parents.update((group["group_id"], group["group_id"]) for group in annotation.get("rigid_groups") or ())

    def root(group):
        while parents[group] != group:
            group = parents[group]
        return group

    # Fixed joints connect pieces of the same rigid body, including links
    # with no mesh of their own.
    for joint in annotation.get("joints") or ():
        parent, child = joint.get("parent_group"), joint.get("child_group")
        if joint.get("type") == "fixed" and parent in parents and child in parents:
            parents[root(child)] = root(parent)
    groups, part_owners = np.unique([root(group) for group in part_groups], return_inverse=True)
    if len(groups) < 2:
        return None

    with np.load(mesh_path, allow_pickle=False) as archive:
        faces = archive["f"]
        if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0):
            raise ValueError(f"invalid ArticulateRoom triangles for gap supervision: {mesh_path}")
        face_parts = archive["fp"] if "fp" in archive else archive.get("face_parts")
        if face_parts is None:
            vertex_parts = archive["vp"] if "vp" in archive else archive.get("vertex_parts")
            if vertex_parts is None:
                return None
            if vertex_parts.ndim != 1 or faces.max() >= len(vertex_parts):
                raise ValueError(f"invalid ArticulateRoom vertex part labels: {mesh_path}")
            triangle_parts = vertex_parts[faces]
            if not np.all(triangle_parts == triangle_parts[:, :1]):
                return None
            face_parts = triangle_parts[:, 0]
    if (face_parts.shape != (len(faces),) or not np.issubdtype(face_parts.dtype, np.integer)
            or face_parts.min() < 0 or face_parts.max() >= len(part_owners)):
        raise ValueError(f"invalid ArticulateRoom face part labels: {mesh_path}")
    return faces, part_owners[face_parts]


def _identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns}


def _scene_geometry_cache_path(cache: Path, root: Path, load_materials: bool) -> Path:
    key = hashlib.sha256(json.dumps([
        _SCENE_GEOMETRY_CONTRACT, _MESH_CONTRACT, str(root), load_materials,
    ]).encode()).hexdigest()
    return cache / "scene_geometry" / key[:2] / f"{key}.json"


def _read_scene_geometry_cache(path: Path, root: Path) -> dict[str, Any] | None:
    """Validate static inputs without reading NPZ vertices or annotations."""
    try:
        saved = _read(path)
        if saved.get("contract") != _SCENE_GEOMETRY_CONTRACT:
            return None
        scene = saved["scene"]
        if (scene["_dtt_root"] != str(root)
                or scene["schema_version"] != "articulate_room_training_v1"):
            return None
        if not saved["dependencies"] or not saved["meshes"]:
            return None
        for name, identity in saved["dependencies"].items():
            if _identity(Path(name)) != identity:
                return None
        if not all(Path(name).is_file() for name in saved["meshes"]):
            return None
        return scene
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # A missing, interrupted or stale derived cache is rebuilt from source.
        return None


def _write_scene_geometry_cache(
    path: Path, scene: dict[str, Any], identities: dict[str, dict[str, Any]],
) -> None:
    # Never publish geometry with a fingerprint taken after an input changed
    # during conversion. Record identities before reading each source below.
    try:
        if any(_identity(Path(name)) != identity for name, identity in identities.items()):
            return
    except OSError:
        return
    meshes = [obj["model"]["path"] for obj in scene["objects"]
              if (obj.get("model") or {}).get("path")]
    saved = dict(contract=_SCENE_GEOMETRY_CONTRACT, dependencies=identities,
                 meshes=meshes, scene=scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(saved, stream, ensure_ascii=False, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cached_mesh(record: dict[str, Any], vertices: np.ndarray, faces: np.ndarray,
                 colors: np.ndarray, cache_root: Path) -> Path:
    native = record["art"]
    paths = [Path(native["mesh"])]
    if native.get("annotation"):
        paths.append(Path(native["annotation"]))
    identity = {"contract": _MESH_CONTRACT, "sources": [_identity(p) for p in paths],
                "joint_values": native.get("joint_values", {})}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_root / "art_meshes" / key[:2] / f"{key}.glb"
    if path.is_file():
        return path
    # A minimal GLB avoids dependency on trimesh exporters and preserves the
    # NPZ face order used by the recorded USD material face subsets.
    positions = np.ascontiguousarray(vertices, dtype="<f4")
    indices = np.ascontiguousarray(faces, dtype="<u4")
    color_bytes = np.ascontiguousarray(colors, dtype="<f4")
    chunks = [positions.tobytes(), indices.tobytes(), color_bytes.tobytes()]
    views, offset = [], 0
    for index, data in enumerate(chunks):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data),
                      "target": 34963 if index == 1 else 34962})
        chunks[index] = data + b"\0" * (-len(data) % 4)
        offset += len(chunks[index])
    document = {
        "asset": {"version": "2.0", "generator": _MESH_CONTRACT},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 2},
                                      "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": offset}], "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3",
             "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": int(indices.size), "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": len(colors), "type": "VEC3"},
        ],
    }
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    binary = b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(struct.pack("<III", 0x46546C67, 2, 28 + len(header) + len(binary)))
            stream.write(struct.pack("<II", len(header), 0x4E4F534A))
            stream.write(header)
            stream.write(struct.pack("<II", len(binary), 0x004E4942))
            stream.write(binary)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def read_art_scene(
    scene_root: str | Path, *, cache_root: str | Path | None = None,
    load_meshes: bool = True,
    load_materials: bool = True,
    cache_geometry: bool = False,
) -> dict[str, Any]:
    """Normalize ``render/<room>/cameras.json`` to the shared scene contract.

    ``load_meshes=False`` retains native paths and current world transforms
    for consumers that load only one labelled object, avoiding eager GLBs.
    ``cache_geometry=True`` persists the fully normalized scene under cache_root,
    validating all source dependencies and GLB existence on subsequent loads.
    Raster data, view selection, noisy observations and neural outputs stay online.
    """
    root = Path(scene_root).expanduser().resolve()
    if cache_root is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "phys_world" / "art"
    cache = Path(cache_root).expanduser().resolve()
    geometry_path = (
        _scene_geometry_cache_path(cache, root, load_materials)
        if cache_geometry and load_meshes else None
    )
    if geometry_path is not None:
        cached = _read_scene_geometry_cache(geometry_path, root)
        if cached is not None:
            return cached
    identities: dict[str, dict[str, Any]] = {}

    def remember(path: Path) -> None:
        if geometry_path is not None and str(path) not in identities:
            identities[str(path)] = _identity(path)

    dataset_root = root.parent.parent
    camera_path = root / "cameras.json"
    remember(camera_path)
    cameras = _read(camera_path)
    source_path = dataset_root / str(cameras["scene"])
    remember(source_path)
    source = _read(source_path)
    if (not str(cameras.get("format_version", "")).startswith("articulate-room-render-")
            or source.get("format_version") != "articulate-room-1.0"
            or cameras.get("units") != "meter" or source.get("units") != "meter"
            or cameras.get("world_up") != "+Z" or source.get("up_axis") != "Z"
            or cameras.get("camera_axes") != ART_CAMERA_AXES
            or cameras.get("pixel_centers") != ART_PIXEL_CENTERS):
        raise ValueError(f"unsupported ArticulateRoom coordinate convention: {camera_path}")
    depth = cameras["depth"]
    if any(depth.get(k) != v for k, v in dict(encoding="uint16", scale_to_meters=0.001, invalid=0, type="camera_z").items()):
        raise ValueError(f"expected millimetre camera-Z ArticulateRoom depth: {camera_path}")
    camera_records = cameras["cameras"]
    camera_count = int(cameras["camera_count"])
    if camera_count < 1 or len(camera_records) != camera_count:
        raise ValueError(f"incomplete ArticulateRoom camera manifest: {camera_path}")
    # DTT selects scene['frames'][view_index], so sorting alone is insufficient:
    # the native IDs must also form the complete zero-based range.
    camera_records = sorted(camera_records, key=lambda camera: int(camera["id"]))
    if [int(camera["id"]) for camera in camera_records] != list(range(camera_count)):
        raise ValueError(f"ArticulateRoom view indices must be contiguous from zero: {camera_path}")
    room_id = str(cameras["scene_id"])
    if source.get("scene_id") != room_id or root.name != room_id:
        raise ValueError(f"ArticulateRoom scene identity mismatch: {source_path}")
    scene_id = f"art__{room_id}"
    dependencies = {camera_path, source_path}
    originals = {str(item["id"]): item for item in source.get("objects", ())}
    annotation_cache: dict[str, dict[str, Any]] = {}
    world_matrices: dict[str, np.ndarray] = {}
    visiting: set[str] = set()

    def annotation(item: dict[str, Any]) -> dict[str, Any]:
        path = dataset_root / item["annotation"]
        dependencies.add(path)
        remember(path)
        if str(path) not in annotation_cache:
            annotation_cache[str(path)] = _read(path)
        return annotation_cache[str(path)]

    def world(item: dict[str, Any]) -> np.ndarray:
        identifier = str(item["id"])
        if identifier in world_matrices:
            return world_matrices[identifier]
        if identifier in visiting:
            raise ValueError(f"cyclic ArticulateRoom attachment graph: {identifier}")
        visiting.add(identifier)
        attachment = item.get("attachment")
        if attachment:
            parent = originals[attachment["parent_id"]]
            groups = _group_transforms(annotation(parent), parent.get("joint_values") or {})
            matrix = world(parent) @ groups.get(attachment.get("group_id"), np.eye(4)) @ _matrix(attachment["local_transform"])
        else:
            matrix = _matrix(item["transform"])
        visiting.remove(identifier)
        world_matrices[identifier] = matrix
        return matrix

    labels = cameras["segmentation"]["labels"]
    labels_by_id = {str(value["id"]): (int(key), value) for key, value in labels.items()}
    archive = ((cameras.get("materials") or {}).get("archive") or {}) if load_materials else {}
    objects = []
    for is_background, items in ((False, source.get("objects", ())), (True, source.get("architecture", ()))):
        for item in items:
            identifier = str(item["id"])
            if identifier not in labels_by_id:
                raise ValueError(f"ArticulateRoom object has no segmentation label: {identifier}")
            mask_id, label = labels_by_id[identifier]
            mesh = (dataset_root / item["mesh"]).resolve()
            native = {"mesh": str(mesh), "object_id": identifier, "joint_values": item.get("joint_values") or {}}
            model = {"source_format": "art_npz", "source_path": str(mesh),
                     "vertex_color_space": "linear"}
            object_dependencies = [mesh]
            if item.get("annotation"):
                path = (dataset_root / item["annotation"]).resolve()
                native["annotation"] = model["annotation"] = str(path)
                object_dependencies.append(path)
            material = archive.get("objects", {}).get(identifier)
            if material:
                for name, field in (("material_json", "description"), ("material_usd", "usd_layer")):
                    path = (root / archive["folder"] / material[field]).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(f"missing ArticulateRoom recorded material: {path}")
                    native[name] = str(path)
                    model[name if name != "material_usd" else "material_usda"] = str(path)
                    object_dependencies.append(path)
            if is_background and load_materials:
                native["material"] = item.get("material") or {}
                for name, value in native["material"].items():
                    if name.endswith("_texture") and value:
                        texture_path = (dataset_root / value).resolve()
                        dependencies.add(texture_path)
            for dependency in object_dependencies:
                remember(dependency)
            pose = np.eye(4) if is_background else world(item)
            model["joint_values"] = native["joint_values"]
            record = {"object_id": identifier, "mask_id": mask_id,
                      "category": item.get("category") or label.get("category") or item.get("role"),
                      "is_background": is_background, "subset": "art", "model": model, "art": native,
                      "world_from_canonical_model_dataset_z_up": pose.tolist(),
                      "world_from_model": pose.tolist()}
            if load_meshes:
                vertices, faces, colors = load_object_mesh(record)
                path = _cached_mesh(record, vertices, faces, colors, cache)
                model.update(path=str(path), format="glb", dependencies=[str(p) for p in object_dependencies])
                bounds_vertices = _transform(vertices, pose)
                lower, upper = bounds_vertices.min(axis=0), bounds_vertices.max(axis=0)
                record["bbox_9dof_dataset_z_up"] = np.concatenate(((lower + upper) / 2, np.maximum(upper-lower, 1e-6), np.zeros(3))).tolist()
            objects.append(record)
            dependencies.update(object_dependencies)
    # Unassigned ID zero belongs to the existing merged-background policy.
    if "background" in labels_by_id:
        objects.append({"object_id": "background", "mask_id": labels_by_id["background"][0],
                        "category": "background", "is_background": True, "subset": "art"})
    frames = []
    for camera in camera_records:
        identifier = str(camera["id"])
        index = int(identifier)
        frame = {"view_index": index, "subset": "art", "camera": {
            "camera_to_world": _matrix(camera["camera_to_world_opencv"]).tolist(),
            "camera_axes": {"view": "+Z", "down": "+Y", "right": "+X"},
            "intrinsic": camera["intrinsic"], "resolution": cameras["resolution"]}}
        for target, component in (("rgb", "rgb"), ("instance_id", "segmentation"), ("depth", "depth")):
            settings = cameras[component]
            frame[target] = {"path": str(root / settings["folder"] / f"{identifier}{settings['extension']}")}
        frames.append(frame)
    depth_metadata = {"schema_version": "prepared_metric_depth_v1", "depth_convention": "camera_z",
                      "storage": dict(format="png", dtype="uint16", unit="millimeter", meters_per_stored_unit=0.001, invalid_value=0)}
    result = {"schema_version": "articulate_room_training_v1", "scene_id": scene_id, "subset": "art",
            "scene": {"scene_id": scene_id, "subset": "art", "exported_views": len(frames),
                      "units_in_meters": 1.0, "distance_unit": "meter", "coordinate_system": "right_handed_z_up"},
            "coordinate_system": "right_handed_z_up", "objects": objects, "frames": frames,
            "depth_metadata": depth_metadata, "_dtt_root": str(root),
            "source": {"dataset": "ArticulateRoom20K", "scene": str(source_path),
                       "cameras": str(camera_path), "dataset_root": str(dataset_root),
                       "dependencies": [str(p) for p in sorted(dependencies)]}}
    if geometry_path is not None:
        _write_scene_geometry_cache(geometry_path, result, identities)
    return result
