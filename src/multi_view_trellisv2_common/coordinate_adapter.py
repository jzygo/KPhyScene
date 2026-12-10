"""Dataset camera conventions and first-camera supervision targets."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


BLENDER_FROM_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])
RAW_SYNTHETIC_FROM_OPENCV = np.asarray(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def _matrix4(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1.0e-6):
        raise ValueError(f"{name} has an invalid homogeneous row")
    return matrix


def _assert_rotation(rotation: np.ndarray, name: str) -> None:
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2.0e-4):
        raise ValueError(f"{name} is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=2.0e-4):
        raise ValueError(f"{name} is not right handed")


def camera_to_world_opencv(camera: Mapping[str, Any], subset: str) -> np.ndarray:
    """Convert a formal camera to OpenCV axes, retaining source scene units."""
    raw = _matrix4(camera["camera_to_world"], "camera_to_world")
    axes = camera.get("camera_axes") or camera.get("source_camera_axes") or {}
    view = axes.get("view")

    if subset in {"gen", "real2sim"}:
        if not (
            view == "-Z"
            and axes.get("up") == "+Y"
            and axes.get("right") == "+X"
        ):
            raise ValueError(f"Unexpected Blender camera axes: {axes}")
        result = raw @ BLENDER_FROM_OPENCV
    elif subset == "synthetic":
        if not (
            view == "+X"
            and axes.get("up") == "+Z"
            and axes.get("left") == "+Y"
        ):
            raise ValueError(f"Unexpected Synthetic camera axes: {axes}")
        result = raw.copy()
        result[:3, :3] = raw[:3, :3] @ RAW_SYNTHETIC_FROM_OPENCV
    elif (
        view == "+Z"
        and axes.get("down") == "+Y"
        and axes.get("right") == "+X"
    ):
        result = raw
    else:
        raise ValueError(f"Unsupported camera convention for {subset}: {axes}")

    _assert_rotation(result[:3, :3], "OpenCV camera rotation")
    return result


def compile_first_camera_targets(
    frames: Sequence[Mapping[str, Any]], subset: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return first-from-world, physical down and per-view camera-from-first."""
    if not frames:
        raise ValueError("At least one frame is required to define the first-camera frame")

    cameras = [camera_to_world_opencv(frame["camera"], subset) for frame in frames]
    world_from_first = cameras[0]
    first_from_world = np.linalg.inv(world_from_first)
    gravity_direction = first_from_world[:3, :3] @ np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    gravity_direction /= np.linalg.norm(gravity_direction)

    camera_from_first = np.stack([np.linalg.inv(camera) @ world_from_first for camera in cameras], axis=0)
    camera_from_first[0] = np.eye(4, dtype=np.float64)
    return first_from_world, gravity_direction, camera_from_first


def compile_anchor_from_frames(frames: Sequence[Mapping[str, Any]], subset: str) -> np.ndarray:
    """Return the world-to-first-camera OpenCV transform."""
    first_from_world, _, _ = compile_first_camera_targets(frames, subset)
    return first_from_world


def compile_camera_intrinsics(
    frames: Sequence[Mapping[str, Any]],
    output_size: tuple[int, int],
) -> np.ndarray:
    """Resize per-view intrinsics in the exporter's pixel convention."""
    output_height, output_width = (int(value) for value in output_size)
    if output_height < 1 or output_width < 1:
        raise ValueError("Camera intrinsic output size must be positive")
    result = []
    for frame in frames:
        camera = frame["camera"]
        intrinsic = np.asarray(camera.get("intrinsic"), dtype=np.float64)
        resolution = camera.get("resolution")
        if (
            intrinsic.shape != (3, 3)
            or not np.isfinite(intrinsic).all()
            or intrinsic[0, 0] <= 0
            or intrinsic[1, 1] <= 0
        ):
            raise ValueError("camera.intrinsic must be a valid finite 3x3 matrix")
        if (
            not isinstance(resolution, (list, tuple))
            or len(resolution) != 2
            or int(resolution[0]) < 1
            or int(resolution[1]) < 1
        ):
            raise ValueError("camera.resolution must be [width, height]")
        source_width, source_height = (int(value) for value in resolution)
        resized = intrinsic.copy()
        resized[0, :] *= float(output_width) / float(source_width)
        resized[1, :] *= float(output_height) / float(source_height)
        result.append(resized)
    if not result:
        raise ValueError("At least one frame is required for camera intrinsics")
    return np.stack(result, axis=0)


def euler_intrinsic_zxy(angles: Any) -> np.ndarray:
    """Match the rotation from trimesh.euler_matrix with axes='rzxy'."""
    ai, aj, ak = np.asarray(angles, dtype=np.float64).tolist()
    next_axis = (1, 2, 0, 1)
    i = 1
    j = next_axis[i + 1]
    k = next_axis[i]
    ai, ak = ak, ai
    ai, aj, ak = -ai, -aj, -ak
    si, sj, sk = math.sin(ai), math.sin(aj), math.sin(ak)
    ci, cj, ck = math.cos(ai), math.cos(aj), math.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    matrix = np.eye(3, dtype=np.float64)
    matrix[i, i] = cj * ck
    matrix[i, j] = sj * sc - cs
    matrix[i, k] = sj * cc + ss
    matrix[j, i] = cj * sk
    matrix[j, j] = sj * ss + cc
    matrix[j, k] = sj * cs - sc
    matrix[k, i] = -sj
    matrix[k, j] = cj * si
    matrix[k, k] = cj * ci
    _assert_rotation(matrix, "bbox rotation")
    return matrix


def compile_bbox_target(
    bbox: Any, anchor_from_world: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a world-space 9D box to first-camera targets."""
    bbox = np.asarray(bbox, dtype=np.float64)
    if bbox.shape != (9,) or not np.isfinite(bbox).all():
        raise ValueError("bbox_9dof_dataset_z_up must contain 9 finite values")
    dimensions = bbox[3:6]
    if np.any(dimensions <= 0):
        raise ValueError("bbox dimensions must be positive")
    rotation_world = euler_intrinsic_zxy(bbox[6:9])
    translation = anchor_from_world[:3, :3] @ bbox[:3] + anchor_from_world[:3, 3]
    rotation = anchor_from_world[:3, :3] @ rotation_world
    _assert_rotation(rotation, "anchor object rotation")
    return translation, rotation, np.log(dimensions)
