from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


DEFAULT_INPUT = Path(
    "/data/jizy/phys_world_outputs/infer_output/pipeline_ours_3DFRONT_da3_v2"
)
DEFAULT_CHECKPOINT = Path(
    "/data/jizy/phys_world_outputs/ft_d3_mini_v1/checkpoint_00000800.pt"
)
WORLD_FROM_GLB = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def seed_for(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:4], "little")


def load_mesh(path, transform=None):
    # Physics immediately discards appearance; avoid decoding embedded PNG
    # atlases on every collision preparation / exact-bounds read.
    scene = trimesh.load(str(path), force="scene", process=False, skip_materials=True)
    mesh = scene.to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"No triangle mesh: {path}")
    mesh.visual = trimesh.visual.ColorVisuals(mesh)
    mesh.update_faces(np.isfinite(mesh.area_faces) & (mesh.area_faces > 1.0e-15))
    mesh.remove_unreferenced_vertices()
    if transform is not None:
        mesh.apply_transform(transform)
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Nonfinite mesh: {path}")
    return mesh


def sample_surface(mesh, count, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(mesh.faces), count, p=mesh.area_faces / mesh.area)
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    tri = mesh.triangles[ids]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (
        tri[:, 2] - tri[:, 0]
    ), mesh.face_normals[ids]


def simplify_collision_mesh(mesh, face_limit=5000):
    """Weld exported triangle soup before QEM, preserving the source surface."""
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if len(mesh.faces) > face_limit:
        mesh = mesh.simplify_quadric_decimation(face_count=face_limit)
    return mesh


def bbox_distances(a, b):
    # Exact ft_d3_mini training convention; negative overlap is preserved.
    gaps = np.maximum(a[0] - b[1], b[0] - a[1])
    return float(gaps.min()), float(np.linalg.norm(np.maximum(gaps, 0)))


def pose_matrix(parameters, center):
    """Small world-axis rotation and positive anisotropic scale about AABB center."""
    p = np.asarray(parameters)
    linear = Rotation.from_rotvec(p[3:6]).as_matrix() @ np.diag(np.exp(p[6:9]))
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = center + p[:3] - linear @ center
    return matrix


def transform_points(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def architecture_planes(mesh, length):
    """Extract area-supported horizontal levels and inward wall planes, no object GT."""
    normals, points, areas = mesh.face_normals, mesh.triangles_center, mesh.area_faces
    tol = max(length * 0.003, 1.0e-5)
    horizontal = np.abs(normals[:, 2]) > 0.98
    bins = np.round(points[:, 2] / tol).astype(int)
    levels = []
    for key in np.unique(bins[horizontal]):
        m = horizontal & (bins == key)
        levels.append(
            (float(np.average(points[m, 2], weights=areas[m])), float(areas[m].sum()))
        )
    if not levels:
        raise ValueError("Architecture has no horizontal support plane")
    mid = mesh.bounds[:, 2].mean()
    lower = [v for v in levels if v[0] <= mid]
    upper = [v for v in levels if v[0] > mid]
    floor = max(lower or levels, key=lambda x: x[1])[0]
    ceiling = max(upper, key=lambda x: x[1])[0] if upper else None
    walls = {}
    center = mesh.bounds.mean(0)
    for n, p, area in zip(normals, points, areas):
        if abs(n[2]) > 0.05 or area < length**2 * 1.0e-5:
            continue
        n = n.copy()
        n[2] = 0
        n /= np.linalg.norm(n)
        if n @ (center - p) < 0:
            n *= -1
        d = float(n @ p)
        key = (*np.round(n[:2] / 0.02).astype(int), int(round(d / tol)))
        if key not in walls:
            walls[key] = [n, d, 0.0]
        walls[key][2] += area
    planes = [
        dict(normal=n.tolist(), offset=d, area=a)
        for n, d, a in walls.values()
        if a > length**2 * 0.02
    ]
    return dict(
        floor_z=floor,
        ceiling_z=ceiling,
        walls=planes,
        source="known static room architecture only; no foreground GT",
        horizontal_levels=levels,
    )
