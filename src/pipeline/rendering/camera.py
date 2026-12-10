"""NumPy-only camera conventions shared by the two standalone renderers."""

import numpy as np


def camera_to_world_render(camera: dict, subset: str) -> np.ndarray:
    """World pose for Blender/USD camera axes (+X right, +Y up, -Z view)."""
    raw = np.asarray(camera["camera_to_world"], dtype=np.float64)
    if raw.shape != (4, 4) or not np.isfinite(raw).all():
        raise ValueError("camera_to_world must be a finite 4x4 matrix")
    if not np.allclose(raw[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("camera_to_world has an invalid homogeneous row")
    axes = camera.get("camera_axes") or camera.get("source_camera_axes") or {}
    cv_from_render = np.diag([1.0, -1.0, -1.0, 1.0])
    if subset in {"process", "gen", "real2sim"}:
        if not (axes.get("view") == "-Z" and axes.get("up") == "+Y" and axes.get("right") == "+X"):
            raise ValueError(f"unexpected Blender camera axes: {axes}")
        result = raw.copy()
    elif subset == "synthetic":
        if not (axes.get("view") == "+X" and axes.get("up") == "+Z" and axes.get("left") == "+Y"):
            raise ValueError(f"unexpected synthetic camera axes: {axes}")
        raw_from_cv = np.eye(4)
        raw_from_cv[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        result = raw @ raw_from_cv @ cv_from_render
    elif axes.get("view") == "+Z" and axes.get("down") == "+Y" and axes.get("right") == "+X":
        result = raw @ cv_from_render
    else:
        raise ValueError(f"unsupported camera convention for {subset}: {axes}")
    rotation = result[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-4):
        raise ValueError("camera rotation must be orthonormal and right handed")
    return result
