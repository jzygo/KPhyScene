"""Scene manifests and image adapters shared by training and inference.

FrameSource preserves DTT's committed view-index depth paths and millimetre
conversion. SceneFrameSource preserves the flexible manifest-path adapter,
including floating-point depth and foreground-mask fallbacks. Their distinct
read policies are intentional; moving them here must not change either one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .scene_index import SceneEntry


def read_scene_manifest(
    scene_root: str | Path, *, encoding: str | None = None,
    cache_root: str | Path | None = None,
    cache_geometry: bool = False,
) -> Any:
    """Read a formal payload or adapt a native ArticulateRoom scene."""
    root = Path(scene_root)
    if not (root / "scene_result.json").is_file() and (root / "cameras.json").is_file():
        from .art import read_art_scene

        return read_art_scene(root, cache_root=cache_root, cache_geometry=cache_geometry)
    return json.loads((root / "scene_result.json").read_text(encoding=encoding))


class FrameSource:
    """Committed-raster adapter used by DTT and pipeline."""

    def __init__(self, scene_root: str | Path):
        self.scene_root = Path(scene_root)
        self._native_art = (self.scene_root / "cameras.json").is_file() and not (self.scene_root / "scene_result.json").is_file()
        self._cache: dict[tuple[str, str], np.ndarray] = {}

    @staticmethod
    def _read(path: Path, *, mode: str | None = None) -> np.ndarray:
        with Image.open(path) as image:
            if mode == "rgb":
                return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
            if mode == "depth":
                return np.ascontiguousarray(np.asarray(image, dtype=np.float32), dtype=np.float32) * 0.001
            return np.ascontiguousarray(np.asarray(image), dtype=np.uint16)

    def _component(self, frame: dict[str, Any], component: str) -> np.ndarray:
        if component == "depth" and not self._native_art:
            path = self.scene_root / "render" / "depth" / f"{int(frame['view_index']):04d}.png"
            key = (str(path), component)
            mode = "depth"
        else:
            path = Path(str(frame[component]["path"]))
            if not path.is_absolute():
                path = self.scene_root / path
            key = (str(path), component)
            mode = component if component in {"rgb", "depth"} else None
        if key not in self._cache:
            self._cache[key] = self._read(path, mode=mode)
        return self._cache[key]

    def load_rgb(self, frame: dict[str, Any]) -> np.ndarray:
        return self._component(frame, "rgb")

    def load_instance_id(self, frame: dict[str, Any]) -> np.ndarray:
        return self._component(frame, "instance_id")

    def load_metric_depth(self, frame: dict[str, Any]) -> np.ndarray:
        return self._component(frame, "depth")


def _as_path(path: str | Path, root: str | Path | None = None) -> Path:
    result = Path(str(path)).expanduser()
    if not result.is_absolute() and root is not None:
        result = Path(root).expanduser() / result
    return result


def _scene_root(scene: Mapping[str, Any], explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    value = scene.get("_dtt_root") or scene.get("scene_root")
    if value:
        return Path(str(value)).expanduser()
    frames = scene.get("frames") or []
    if frames:
        frame = frames[0]
        rgb = frame.get("rgb", {}) if isinstance(frame, Mapping) else {}
        path = rgb.get("path") if isinstance(rgb, Mapping) else rgb
        if path:
            candidate = Path(str(path)).expanduser()
            if candidate.is_absolute():
                # .../<scene>/render/rgb/0000.png -> .../<scene>
                parents = candidate.parents
                if len(parents) >= 3 and parents[1].name == "render":
                    return parents[2]
                return candidate.parent
    return Path(".")


def load_scene_manifest(
    scene: Mapping[str, Any] | str | Path,
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Load a formal or native scene, or return a copied scene mapping."""

    if isinstance(scene, Mapping):
        result = dict(scene)
        result.setdefault("_dtt_root", str(_scene_root(result, root)))
        return result
    path = _as_path(scene, root)
    if path.is_dir():
        payload = read_scene_manifest(path, encoding="utf-8")
        if not isinstance(payload, dict):
            raise ValueError(f"scene manifest must contain an object: {path}")
        payload["_dtt_root"] = str(path)
        return payload
    if not path.is_file():
        raise FileNotFoundError(f"scene manifest does not exist: {path}")
    payload = (read_scene_manifest(path.parent, encoding="utf-8")
               if path.name == "cameras.json" else json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(payload, dict):
        raise ValueError(f"scene manifest must contain an object: {path}")
    payload["_dtt_root"] = str(path.parent)
    return payload


class SceneFrameSource:
    """Small image adapter matching the depth-to-translation selector API."""

    def __init__(self, scene_root: str | Path):
        self.scene_root = Path(scene_root).expanduser()
        self._cache: dict[tuple[str, str], np.ndarray] = {}

    @staticmethod
    def _read(path: Path, component: str) -> np.ndarray:
        with Image.open(path) as image:
            if component == "rgb":
                return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
            if component == "depth":
                # Formal depth products are uint16 camera-Z millimetres.  A
                # floating-point image is retained in its native metre units.
                array = np.asarray(image)
                if np.issubdtype(array.dtype, np.integer):
                    return np.ascontiguousarray(array, dtype=np.float32) * 0.001
                return np.ascontiguousarray(array, dtype=np.float32)
            return np.ascontiguousarray(np.asarray(image), dtype=np.uint16)

    def _path(self, frame: Mapping[str, Any], component: str) -> Path:
        value = frame.get(component)
        if isinstance(value, Mapping):
            value = value.get("path")
        if value is None and component == "depth":
            value = f"render/depth/{int(frame['view_index']):04d}.png"
        if value is None:
            raise KeyError(f"frame has no {component} path")
        return _as_path(str(value), self.scene_root)

    def _component(self, frame: Mapping[str, Any], component: str) -> np.ndarray:
        path = self._path(frame, component)
        key = (str(path), component)
        if key not in self._cache:
            self._cache[key] = self._read(path, component)
        return self._cache[key]

    def load_rgb(self, frame: Mapping[str, Any]) -> np.ndarray:
        return self._component(frame, "rgb")

    def load_instance_id(self, frame: Mapping[str, Any]) -> np.ndarray:
        # The full instance raster is needed for the exact boundary/background
        # policy.  ``foreground_instance_id`` is an optional convenience for
        # callers that explicitly request it below.
        if frame.get("instance_id") is None and frame.get("foreground_instance_id") is not None:
            return self.load_foreground_instance_id(frame)
        return self._component(frame, "instance_id")

    def load_foreground_instance_id(self, frame: Mapping[str, Any]) -> np.ndarray:
        if frame.get("foreground_instance_id") is not None:
            value = frame["foreground_instance_id"]
            path = value.get("path") if isinstance(value, Mapping) else value
            path = _as_path(str(path), self.scene_root)
            key = (str(path), "instance_id")
            if key not in self._cache:
                self._cache[key] = self._read(path, "instance_id")
            return self._cache[key]
        return self.load_instance_id(frame)

    def load_metric_depth(self, frame: Mapping[str, Any]) -> np.ndarray:
        return self._component(frame, "depth")


def validate_scene_manifest(
    payload: Mapping[str, Any], scene_root: str | Path, *, subset: str,
    require_depth: bool = True,
) -> None:
    """Validate formal exports and adapted Art scenes at the shared boundary."""
    scene_id = payload.get("scene_id", str(scene_root))
    scene_header = payload.get("scene", {})
    try:
        exported_views = int(scene_header.get("exported_views", -1))
    except (AttributeError, TypeError, ValueError):
        exported_views = -1
    expected_schema = ("articulate_room_training_v1" if subset == "art"
                       else "internscenes_formal_staging_v1")
    if payload.get("schema_version") != expected_schema or exported_views != len(payload.get("frames", [])):
        raise RuntimeError(f"Scene is not a complete formal export: {scene_id}")
    if payload.get("composition_failures"):
        raise RuntimeError(f"Scene has composition failures: {scene_id}")
    if require_depth:
        try:
            depth_meta = (payload["depth_metadata"] if subset == "art" else
                          json.loads((Path(scene_root) / "render" / "depth_metadata.json").read_text(encoding="utf-8")))
            if depth_meta.get("schema_version") != "prepared_metric_depth_v1" or depth_meta.get("depth_convention") != "camera_z":
                raise RuntimeError(f"Scene has no committed metric camera-Z depth: {scene_id}")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Scene depth metadata is incomplete: {scene_id}") from exc


def load_indexed_scene(
    entry: SceneEntry, *, require_depth: bool = True,
    cache: dict[str, dict[str, Any]] | None = None,
    cache_root: str | Path | None = None,
    cache_geometry: bool = False,
) -> dict[str, Any]:
    """Validate a committed export, optionally retaining the DTT scene cache."""
    cached = cache.get(entry.scene_id) if cache is not None else None
    if cached is not None:
        return cached
    payload = read_scene_manifest(entry.path, encoding="utf-8", cache_root=cache_root,
                                  cache_geometry=cache_geometry)
    if len(payload.get("frames", [])) != entry.frame_count:
        raise RuntimeError(f"Scene manifest changed after indexing: {entry.scene_id}")
    validate_scene_manifest(payload, entry.path, subset=entry.subset, require_depth=require_depth)
    payload["_dtt_root"] = entry.path
    if cache is not None:
        cache[entry.scene_id] = payload
    return payload


def scene_entry(dataset: Any, scene_id: str) -> Any:
    """Find a DTT index entry without relying on private index internals."""

    entries = getattr(getattr(dataset, "index", None), "scenes", ())
    for entry in entries:
        if str(getattr(entry, "scene_id", "")) == str(scene_id):
            return entry
    raise KeyError(f"scene {scene_id!r} is not in the depth-to-translation index")


def load_dataset_scene(dataset: Any, scene_id: str) -> dict[str, Any]:
    # DTT has already validated and loaded this draw. Reuse its manifest,
    # especially for native Art scenes whose adaptation also processes meshes.
    cached = getattr(dataset, "_scene_cache", {}).get(str(scene_id))
    if cached is not None:
        return cached
    entry = scene_entry(dataset, scene_id)
    path = Path(str(getattr(entry, "path"))) / "scene_result.json"
    output_dir = getattr(getattr(dataset, "config", None), "output_dir", None)
    payload = read_scene_manifest(path.parent, encoding="utf-8",
        cache_root=Path(output_dir) / "art_cache" if output_dir else None)
    if not isinstance(payload, dict):
        raise ValueError(f"scene manifest is not an object: {path}")
    payload.setdefault("_dtt_root", str(path.parent))
    return payload

