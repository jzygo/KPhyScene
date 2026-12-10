"""File-backed RGB, instance and camera inputs for scene inference."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image

from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv
from pipeline.contracts import SceneInput


_OPENCV_AXES = {"view": "+Z", "down": "+Y", "right": "+X"}


@dataclass
class SceneRasters:
    rgb: np.ndarray
    instances: np.ndarray
    truth: np.ndarray | None

    def load_rgb(self, frame):
        return self.rgb[frame["view_index"]]

    def load_instance_id(self, frame):
        return self.instances[frame["view_index"]]

    def load_metric_depth(self, frame):
        return None if self.truth is None else self.truth[frame["view_index"]]


@dataclass(frozen=True)
class Capture:
    manifest: Path
    scene_id: str
    frames: list
    objects: list | None

    @property
    def depth_source(self):
        return "gt" if self.frames[0].get("depth") else "da3"

    def load(self):
        images, masks, depths = [], [], []
        for frame in self.frames:
            with Image.open(frame["rgb"]) as image:
                images.append(np.asarray(image.convert("RGB")))
            with Image.open(frame["instance_id"]) as image:
                mask = np.asarray(image)
            if mask.ndim != 2 or mask.dtype.kind not in "bui" or (mask < 0).any():
                raise ValueError(f"Expected a nonnegative integer instance raster: {frame['instance_id']}")
            if mask.shape != images[-1].shape[:2] or mask.shape != images[0].shape[:2]:
                raise ValueError(f"All rasters in {self.manifest} must share one resolution")
            masks.append(mask.astype(np.int64, copy=False))
            if self.depth_source == "gt":
                depths.append(_read_depth(frame, mask.shape))
            camera = frame["camera"]
            size = list(mask.shape[::-1])
            if camera.get("resolution", size) != size:
                raise ValueError(f"Camera resolution and raster dimensions differ: {frame['rgb']}")
            camera["resolution"] = size

        instances = np.stack(masks)
        ids = set().union(*(map(int, np.unique(mask)) for mask in masks))
        objects = _object_records(self.objects, ids)
        rasters = SceneRasters(np.stack(images), instances, np.stack(depths) if depths else None)
        scene = {
            "scene_id": self.scene_id,
            "subset": "art",
            "coordinate_system": "right_handed_z_up",
            "scene": {"units_in_meters": 1.0, "distance_unit": "metre", "exported_views": len(self.frames)},
            "source": {"manifest": str(self.manifest)},
            "objects": objects,
            "frames": self.frames,
        }
        source = SceneInput(self.scene_id, "art", self.manifest.parent, scene, self.frames, None)
        return source, rasters


def _object_records(registry, visible_ids):
    if registry is None:
        return [{"mask_id": label, "object_id": f"object_{label:05d}", "is_background": label == 0}
                for label in sorted(visible_ids)]
    by_id = {}
    for record in registry:
        label = record.get("mask_id")
        if type(label) is not int or label < 0 or label in by_id:
            raise ValueError("Object mask_id values must be unique nonnegative integers")
        name = record.get("object_id", f"object_{label:05d}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Object names must be nonempty strings")
        # The capture registry supplies identities only. GT meshes and transforms
        # from formal dataset manifests are discarded at the input boundary.
        by_id[label] = dict(mask_id=label, object_id=name, category=record.get("category"),
                            is_background=label == 0 or bool(record.get("is_background", False)))
    by_id.setdefault(0, dict(mask_id=0, object_id="background", is_background=True))
    unknown = visible_ids - by_id.keys()
    if unknown:
        raise ValueError(f"Instance masks contain IDs absent from the object registry: {sorted(unknown)}")
    return [by_id[label] for label in sorted(visible_ids)]


def _read_depth(frame, shape):
    path = Path(frame["depth"])
    if path.suffix.lower() == ".npy":
        raster = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            raster = np.asarray(image)
    if raster.shape != shape or raster.dtype.kind not in "fui":
        raise ValueError(f"Expected a camera-Z depth raster with shape {shape}: {path}")
    scale = frame.get("depth_scale", 1.0 if raster.dtype.kind == "f" else 0.001)
    if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"depth_scale must specify positive metres per stored unit: {path}")
    depth = raster.astype(np.float32) * scale
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0.0)


def _manifest_path(value, root):
    path = root / Path(value).expanduser()
    if path.is_dir():
        path /= "scene_result.json"
    return path.resolve(strict=True)


def _file(value, root, field):
    if isinstance(value, dict):
        value = value.get("path")
    if not isinstance(value, str) or not value:
        raise ValueError(f"Every frame requires {field}")
    path = root / Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path.resolve())


def _frame(raw, index, root, subset, ignore_depth):
    camera = raw.get("camera")
    if not isinstance(camera, dict) or {"intrinsic", "camera_to_world"} - camera.keys():
        raise ValueError(f"Every view requires camera.intrinsic and camera.camera_to_world: {root}, view {index}")
    camera = dict(camera)
    camera.setdefault("camera_axes", camera.get("source_camera_axes") or _OPENCV_AXES)
    pose = camera_to_world_opencv(camera, subset)
    k = np.asarray(camera["intrinsic"], dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose([k[0, 1], k[1, 0]], 0)):
        raise ValueError(f"Camera intrinsic must be a finite pinhole matrix: {root}, view {index}")
    frame = dict(view_index=index, source_view_index=raw.get("view_index", index),
                 camera={"camera_to_world": pose.tolist(), "camera_axes": _OPENCV_AXES,
                         "intrinsic": k.tolist()},
                 rgb=_file(raw.get("rgb"), root, "RGB"),
                 instance_id=_file(raw.get("instance_id", raw.get("mask")), root, "instance_id"))
    if "resolution" in camera:
        frame["camera"]["resolution"] = list(camera["resolution"])
    if not ignore_depth and raw.get("depth") is not None:
        frame["depth"] = _file(raw["depth"], root, "depth")
        if "depth_scale" in raw:
            frame["depth_scale"] = raw["depth_scale"]
    return frame


def _capture(path, record, indices, ignore_depth):
    frames = record.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Expected a nonempty frames list in {path}")
    if indices is not None:
        if (not isinstance(indices, list) or any(type(i) is not int or i < 0 or i >= len(frames) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f"view_indices must be distinct zero-based frame positions in {path}")
        frames = [frames[i] for i in indices]
    if not 1 <= len(frames) <= 16:
        raise ValueError(f"Provide 1–16 views in each capture: {path}")
    if record.get("scene", {}).get("units_in_meters", 1) != 1:
        raise ValueError(f"Camera translations must be in metres: {path}")
    subset = record.get("subset", "art")
    parsed = [_frame(row, i, path.parent, subset, ignore_depth) for i, row in enumerate(frames)]
    if any("depth" in frame for frame in parsed) and not all("depth" in frame for frame in parsed):
        raise ValueError(f"Provide GT depth for every selected frame in a capture or omit it: {path}")
    return Capture(path, str(record.get("scene_id", path.stem)), parsed, record.get("objects"))


def load_scene_inputs(path, *, ignore_depth=False):
    path = _manifest_path(path, Path.cwd())
    record = json.loads(path.read_text(encoding="utf-8"))
    scene_id = str(record.get("scene_id", path.stem))
    architecture = []
    for surface in record.get("architecture", []):
        center = np.asarray(surface["center"], dtype=np.float64)
        size = np.asarray(surface["size"], dtype=np.float64)
        if (center.shape != (3,) or size.shape != (3,) or not np.isfinite(center).all()
                or not np.isfinite(size).all() or (size <= 0).any()):
            raise ValueError(f"Architecture boxes require finite world centres and positive sizes: {path}")
        architecture.append(dict(center=center, size=size, category=surface.get("category", "architecture")))
    if "captures" not in record:
        return scene_id, [_capture(path, record, None, ignore_depth)], architecture
    if "frames" in record or not record["captures"]:
        raise ValueError("Use either frames or a nonempty captures list")
    captures = []
    for item in record["captures"]:
        if "manifest" in item:
            manifest = _manifest_path(item["manifest"], path.parent)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        else:
            manifest, payload = path, item
        captures.append(_capture(manifest, payload, item.get("view_indices"), ignore_depth))
    return scene_id, captures, architecture
