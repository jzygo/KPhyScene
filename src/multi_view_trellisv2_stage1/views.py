"""Scene/view loading for the partial-geometry TRELLIS.2 stage-1 path.

View selection uses the shared region/quality-rank policy. The requested
view count is an upper bound; a sampled region is never filled from another.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from multi_view_trellisv2_common.coordinate_adapter import (
    BLENDER_FROM_OPENCV,
    RAW_SYNTHETIC_FROM_OPENCV,
    compile_camera_intrinsics,
    compile_first_camera_targets as _compile_first_camera_targets,
)
# Preserve the existing adapter and helper imports for external callers.
from multi_view_trellisv2_common.scene_io import (
    SceneFrameSource,
    _as_path,
    _scene_root,
    load_scene_manifest,
)
from multi_view_trellisv2_common.taxonomy import is_semantic_background_category


_FrameSource = SceneFrameSource


def _subset(scene: Mapping[str, Any]) -> str:
    value = scene.get("subset")
    if value:
        return str(value)
    header = scene.get("scene")
    if isinstance(header, Mapping) and header.get("subset"):
        return str(header["subset"])
    scene_id = scene.get("scene_id") or (header.get("scene_id") if isinstance(header, Mapping) else "")
    return str(scene_id).split("__", 1)[0] if scene_id else "gen"


def _normalise_record(record: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(record)
    value["is_background"] = bool(record.get("is_background"))
    if is_semantic_background_category(record.get("category")):
        value["is_background"] = True
    return value


def normalize_object_registry(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Apply exporter and semantic background labels once."""

    return [_normalise_record(item) for item in scene.get("objects", [])]


_normalize_background_registry = normalize_object_registry


def _boundary_filter(masks: Sequence[np.ndarray], foreground_ids: Iterable[int]) -> set[int]:
    try:
        from depth_to_translation.data import filter_boundary_background_mask_ids  # type: ignore

        return set(filter_boundary_background_mask_ids(masks, foreground_ids))
    except (ImportError, OSError, AttributeError):
        candidates = {int(v) for v in foreground_ids}
        filtered: set[int] = set()
        for value in candidates:
            visible = [np.asarray(mask) == value for mask in masks]
            visible = [item for item in visible if item.any()]
            if visible and all(
                bool(item[0].any() or item[-1].any() or item[:, 0].any() or item[:, -1].any())
                for item in visible
            ):
                filtered.add(value)
        return filtered


@dataclass
class ObjectFilterResult:
    """Foreground records and the IDs folded into the discarded background."""

    foreground: list[dict[str, Any]]
    background_ids: set[int] = field(default_factory=set)
    boundary_background_ids: set[int] = field(default_factory=set)
    all_records: list[dict[str, Any]] = field(default_factory=list)

    def __iter__(self):
        # Convenient ``foreground, background_ids, boundary_ids = result``
        # unpacking while retaining named fields for the trainer.
        yield self.foreground
        yield self.background_ids
        yield self.boundary_background_ids


def filter_scene_objects(
    scene: Mapping[str, Any],
    masks: Sequence[Any] | None = None,
    *,
    apply_boundary: bool = True,
) -> ObjectFilterResult:
    """Replicate DTT semantic/background and boundary object filtering.

    Background records and boundary-only foreground IDs are returned as
    ``background_ids``; only visible, surviving foreground records are sent to
    the reconstruction path.  Background geometry is intentionally not
    synthesized here because multi_view_trellisv2_stage1 discards the merged background.
    """

    records = normalize_object_registry(scene)
    background_ids = {int(item["mask_id"]) for item in records if item["is_background"] and "mask_id" in item}
    foreground = [item for item in records if not item["is_background"]]
    # ``masks`` is commonly a tuple/list, but callers that stack views may
    # pass a NumPy ``[V,H,W]`` array.  Testing an ndarray directly in
    # ``masks or []`` raises the ambiguous-truth-value error for V>1.
    mask_arrays = [np.asarray(mask) for mask in (masks if masks is not None else [])]
    if mask_arrays:
        visible = {int(item["mask_id"]) for item in foreground if any(np.any(mask == int(item["mask_id"])) for mask in mask_arrays)}
        foreground = [item for item in foreground if int(item.get("mask_id", -1)) in visible]
    boundary_ids: set[int] = set()
    if apply_boundary and mask_arrays and foreground:
        boundary_ids = _boundary_filter(mask_arrays, (int(item["mask_id"]) for item in foreground))
        if boundary_ids:
            background_ids.update(boundary_ids)
            foreground = [item for item in foreground if int(item["mask_id"]) not in boundary_ids]
    foreground.sort(key=lambda item: int(item.get("mask_id", 0)))
    return ObjectFilterResult(foreground, background_ids, boundary_ids, records)


def filter_foreground_objects(
    scene: Mapping[str, Any],
    masks: Sequence[Any] | None = None,
    *,
    apply_boundary: bool = True,
) -> list[dict[str, Any]]:
    """Return only foreground records that should enter multi_view_trellisv2_stage1."""

    return filter_scene_objects(scene, masks, apply_boundary=apply_boundary).foreground


filter_objects = filter_foreground_objects


def object_mask(mask: Any, mask_id: int | Mapping[str, Any]) -> np.ndarray:
    """Return a boolean mask for a record or integer instance ID."""

    if isinstance(mask_id, Mapping):
        mask_id = int(mask_id.get("mask_id", -1))
    return np.asarray(mask) == int(mask_id)


def largest_mask_view(mask_id: int | Mapping[str, Any], masks: Sequence[Any]) -> int | None:
    """Index of the selected view with the largest visible object area."""

    if isinstance(mask_id, Mapping):
        mask_id = int(mask_id.get("mask_id", -1))
    areas = [int(np.count_nonzero(np.asarray(mask) == int(mask_id))) for mask in masks]
    if not areas or max(areas) <= 0:
        return None
    return int(np.argmax(np.asarray(areas)))


def largest_mask_view_index(mask_id: int | Mapping[str, Any], masks: Sequence[Any]) -> int:
    value = largest_mask_view(mask_id, masks)
    return -1 if value is None else value


def select_scene_views(
    config_or_scene: Any,
    scene: Mapping[str, Any] | int | None = None,
    count: int | None = None,
    seed: int = 0,
    *,
    use_metric_depth: bool = True,
) -> list[dict[str, Any]]:
    """Select a DTT-compatible view subset.

    The preferred call is ``select_scene_views(config, scene, count, seed)``.
    For lightweight callers ``select_scene_views(scene, count=4, seed=...)``
    is also accepted.
    """

    config = None
    # A plain scene mapping is the convenient one-argument form.  A mapping
    # without frames followed by a second mapping is instead interpreted as a
    # dict-style configuration, mirroring the object-style API below.
    config_mapping = (
        isinstance(config_or_scene, Mapping)
        and isinstance(scene, Mapping)
        and "frames" not in config_or_scene
    )
    if isinstance(config_or_scene, Mapping) and not config_mapping:
        scene_payload = dict(config_or_scene)
        if isinstance(scene, (int, np.integer)) and count is None:
            count = int(scene)
    else:
        config = config_or_scene
        if scene is None or isinstance(scene, (int, np.integer)):
            raise TypeError("select_scene_views(config, scene, count, seed) requires a scene")
        scene_payload = dict(scene)
    frames = [dict(item) for item in scene_payload.get("frames", [])]
    if count is None:
        count = len(frames)
    count = int(count)
    if not frames:
        raise ValueError("scene has no frames")
    from multi_view_trellisv2_common.view_selection import select_scene_views as select_region

    workers = (config.get("io_workers", config.get("workers", 1)) if isinstance(config, Mapping)
               else getattr(config, "io_workers", getattr(config, "workers", 1)))
    selection = select_region(
        scene_payload, count, int(seed), source=SceneFrameSource(_scene_root(scene_payload)),
        workers=int(workers), use_metric_depth=use_metric_depth,
    )
    by_id = {int(frame["view_index"]): frame for frame in frames}
    return [by_id[index] for index in selection["view_indices"]]


select_views = select_scene_views


def view_count_for_step(
    step: int,
    buckets: Sequence[int] = (1, 2, 4, 8, 16),
    *,
    randomize: bool = False,
    seed: int | None = None,
) -> int:
    """Map a training step to the established [1,2,4,8,16] view bucket."""

    values = tuple(int(value) for value in buckets)
    if not values or any(value < 1 for value in values):
        raise ValueError("view buckets must contain positive values")
    if randomize:
        rng = random.Random(seed if seed is not None else int(step))
        return int(rng.choice(values))
    return int(values[int(step) % len(values)])


step_view_count = view_count_for_step
view_count_for_training_step = view_count_for_step


def compile_camera_transforms(
    frames: Sequence[Mapping[str, Any]],
    subset: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``first_from_world, gravity, camera_from_first`` transforms."""

    if not frames:
        raise ValueError("at least one frame is required")
    try:
        return _compile_first_camera_targets(frames, str(subset))
    except (ValueError, KeyError, AttributeError):
        # Keep support for hand-built frames that omit camera axes.
        cameras = [camera_to_world_opencv(frame["camera"], subset) for frame in frames]
        world_from_first = cameras[0]
        first_from_world = np.linalg.inv(world_from_first)
        relative = np.stack([np.linalg.inv(camera) @ world_from_first for camera in cameras], axis=0)
        relative[0] = np.eye(4)
        gravity = first_from_world[:3, :3] @ np.asarray([0.0, 0.0, -1.0])
        gravity /= max(np.linalg.norm(gravity), 1.0e-12)
        return first_from_world, gravity, relative


compile_first_camera_targets = compile_camera_transforms


def camera_to_world_opencv(camera: Mapping[str, Any], subset: str) -> np.ndarray:
    """Dependency-light copy of the formal camera-axis conversion."""

    raw = np.asarray(camera["camera_to_world"], dtype=np.float64)
    if raw.shape != (4, 4):
        raise ValueError("camera_to_world must have shape (4,4)")
    subset = str(subset).lower()
    axes = camera.get("camera_axes") or camera.get("source_camera_axes") or {}
    view = axes.get("view")
    if subset in {"gen", "real2sim"}:
        # Keep permissive for hand-built tests that omit axis metadata.
        if axes and not (view == "-Z" and axes.get("up") == "+Y" and axes.get("right") == "+X"):
            raise ValueError(f"unexpected Blender camera axes: {axes}")
        result = raw @ BLENDER_FROM_OPENCV
    elif subset == "synthetic":
        if axes and not (view == "+X" and axes.get("up") == "+Z" and axes.get("left") == "+Y"):
            raise ValueError(f"unexpected synthetic camera axes: {axes}")
        result = raw.copy()
        result[:3, :3] = raw[:3, :3] @ RAW_SYNTHETIC_FROM_OPENCV
    else:
        result = raw
    return result


def compile_intrinsics(
    frames: Sequence[Mapping[str, Any]],
    output_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compile per-view camera intrinsics, optionally resizing to H×W."""

    if not frames:
        raise ValueError("at least one frame is required")
    if output_size is None:
        result = [np.asarray(frame["camera"]["intrinsic"], dtype=np.float64) for frame in frames]
        return np.stack(result)
    try:
        return compile_camera_intrinsics(frames, output_size)
    except (ValueError, KeyError, AttributeError):
        h, w = (int(v) for v in output_size)
        values = []
        for frame in frames:
            camera = frame["camera"]
            matrix = np.asarray(camera["intrinsic"], dtype=np.float64).copy()
            resolution = camera.get("resolution", [w, h])
            matrix[0] *= w / float(resolution[0])
            matrix[1] *= h / float(resolution[1])
            values.append(matrix)
        return np.stack(values)


def load_view_bundle(
    scene: Mapping[str, Any] | str | Path,
    *,
    config: Any | None = None,
    view_indices: Sequence[int] | None = None,
    view_count: int | None = None,
    step: int | None = None,
    seed: int = 0,
    include_depth: bool = True,
    use_metric_depth: bool = True,
    root: str | Path | None = None,
) -> "ViewBundle":
    """Load selected RGB/mask/depth products and camera transforms."""

    payload = load_scene_manifest(scene, root=root)
    frames_all = [dict(item) for item in payload.get("frames", [])]
    if not frames_all:
        raise ValueError("scene has no frames")
    if view_indices is not None:
        indices = [int(value) for value in view_indices]
        if not indices or len(set(indices)) != len(indices) or any(value < 0 or value >= len(frames_all) for value in indices):
            raise ValueError("view_indices must be unique and in range")
        frames = [frames_all[value] for value in indices]
    else:
        if view_count is None:
            buckets = getattr(config, "view_buckets", (1, 2, 4, 8, 16))
            view_count = view_count_for_step(0 if step is None else int(step), buckets)
        frames = select_scene_views(config or payload, payload, int(view_count), int(seed), use_metric_depth=use_metric_depth)
        indices = [int(frame.get("view_index", index)) for index, frame in enumerate(frames)]
    source = SceneFrameSource(_scene_root(payload))
    rgb = tuple(source.load_rgb(frame) for frame in frames)
    masks = tuple(source.load_instance_id(frame) for frame in frames)
    depths = tuple(source.load_metric_depth(frame) for frame in frames) if include_depth else tuple(None for _ in frames)
    first_from_world, gravity, camera_from_first = compile_camera_transforms(frames, _subset(payload))
    if rgb:
        intrinsics = compile_intrinsics(frames, (int(rgb[0].shape[0]), int(rgb[0].shape[1])))
    else:
        intrinsics = compile_intrinsics(frames)
    return ViewBundle(
        scene=payload,
        frames=tuple(frames),
        indices=tuple(indices),
        rgb=rgb,
        masks=masks,
        depths=depths,
        intrinsics=intrinsics,
        first_from_world=first_from_world,
        gravity=gravity,
        camera_from_first=camera_from_first,
    )


@dataclass
class ViewBundle:
    scene: dict[str, Any]
    frames: tuple[dict[str, Any], ...]
    indices: tuple[int, ...]
    rgb: tuple[np.ndarray, ...]
    masks: tuple[np.ndarray, ...]
    depths: tuple[np.ndarray | None, ...]
    intrinsics: np.ndarray
    first_from_world: np.ndarray
    gravity: np.ndarray
    camera_from_first: np.ndarray

    @property
    def view_count(self) -> int:
        return len(self.frames)


load_selected_views = load_view_bundle
load_scene = load_scene_manifest
read_scene = load_scene_manifest


def overlay_mask(
    rgb: Any,
    mask: Any,
    *,
    color: tuple[int, int, int] = (255, 64, 32),
    alpha: float = 0.45,
) -> np.ndarray:
    """Return an RGB mask overlay used by periodic evaluation."""

    image = np.asarray(rgb, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("rgb must have shape [H,W,3]")
    active = np.asarray(mask).astype(bool)
    if active.shape != image.shape[:2]:
        y = np.minimum((np.arange(image.shape[0]) * active.shape[0] / image.shape[0]).astype(int), active.shape[0] - 1)
        x = np.minimum((np.arange(image.shape[1]) * active.shape[1] / image.shape[1]).astype(int), active.shape[1] - 1)
        active = active[np.ix_(y, x)]
    result = image.copy()
    result[active] = (1.0 - float(alpha)) * result[active] + float(alpha) * np.asarray(color, dtype=np.float32)
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


__all__ = [
    "ObjectFilterResult",
    "SceneFrameSource",
    "ViewBundle",
    "_FrameSource",
    "compile_camera_transforms",
    "compile_first_camera_targets",
    "compile_intrinsics",
    "camera_to_world_opencv",
    "filter_foreground_objects",
    "filter_objects",
    "filter_scene_objects",
    "largest_mask_view",
    "largest_mask_view_index",
    "load_scene_manifest",
    "load_scene",
    "load_selected_views",
    "load_view_bundle",
    "normalize_object_registry",
    "object_mask",
    "overlay_mask",
    "select_scene_views",
    "select_views",
    "read_scene",
    "step_view_count",
    "view_count_for_step",
    "view_count_for_training_step",
]
