"""Surface influence masks and current-pose kinematics; no model dependencies.

All axes/pivots share the current object-local reference frame. A controller
mask includes its entire descendant subtree. Owner -1 denotes the fixed root.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

from .art import _group_transforms, _motion, _transform

CONTRACT = "art_current_pose_joint_influence_v1"


class UnusableArticulation(ValueError):
    """An asset cannot supply complete single-axis supervision."""


@dataclass
class Articulation:
    joint_ids: list[str]
    types: np.ndarray  # 0 revolute, 1 prismatic
    axes: np.ndarray  # [J,3], unit vectors
    pivots: np.ndarray  # [J,3]; ignored for prismatic
    ranges: np.ndarray  # [J,2], delta from current pose
    limit_kind: np.ndarray  # 0 finite, 1 unbounded, 2 unknown
    parents: np.ndarray  # [J], nearest controller ancestor
    part_influence: np.ndarray  # [original parts,J], bool
    part_owner: np.ndarray  # [original parts], -1 or controller

    def __len__(self) -> int:
        return len(self.joint_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": CONTRACT,
            "joint_ids": self.joint_ids,
            **{
                name: getattr(self, name).tolist()
                for name in (
                    "types",
                    "axes",
                    "pivots",
                    "ranges",
                    "limit_kind",
                    "parents",
                )
            },
        }


def build_articulation(
    annotation: Mapping[str, Any],
    values: Mapping[str, Any],
    local_from_asset: np.ndarray,
    *,
    max_joints: int = 16,
) -> Articulation:
    """Rebase an authored tree at its current pose and collapse fixed edges.

    Unsupported/unknown motion is rejected, never relabelled as fixed. Empty
    joint lists are usable negatives only when the annotation is ready.
    """
    if annotation.get("status") != "ready":
        raise UnusableArticulation("annotation is not ready")
    groups = {g["group_id"] for g in annotation.get("rigid_groups") or []}
    parts = annotation.get("parts") or []
    edges = annotation.get("joints") or []
    if not groups or not parts:
        raise UnusableArticulation("missing parts or rigid groups")
    if any(j.get("type") not in {"fixed", "revolute", "prismatic"} for j in edges):
        raise UnusableArticulation("unsupported joint type (ball/floating/unknown)")
    if any(
        j.get("parent_group") not in groups or j.get("child_group") not in groups
        for j in edges
    ):
        raise UnusableArticulation("missing joint parent/child")
    if any(p.get("rigid_group_id") not in groups for p in parts):
        raise UnusableArticulation("unassigned part")
    incoming = {j["child_group"]: j for j in edges}
    if len(incoming) != len(edges):
        raise UnusableArticulation("multiple incoming joints")
    joints = [j for j in edges if j["type"] != "fixed"]
    if len(joints) > max_joints:
        raise UnusableArticulation(f"{len(joints)} joints exceed capacity {max_joints}")
    index = {j["joint_id"]: i for i, j in enumerate(joints)}
    if len({j["joint_id"] for j in edges}) != len(edges):
        raise UnusableArticulation("duplicate joint IDs")

    def ancestors(group):
        result, seen = [], set()
        while group in incoming:
            if group in seen:
                raise UnusableArticulation("cyclic joint graph")
            seen.add(group)
            edge = incoming[group]
            if edge["joint_id"] in index:
                result.append(index[edge["joint_id"]])
            group = edge["parent_group"]
        return result

    for gid in groups:
        ancestors(gid)
    H = np.asarray(local_from_asset, np.float64)
    if H.shape != (4, 4) or not np.isfinite(H).all():
        raise ValueError("local_from_asset must be a finite 4x4 similarity")
    alpha = float(np.linalg.norm(H[:3, 0]))
    R = H[:3, :3] / max(alpha, 1e-20)
    if (
        alpha <= 0
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
        or np.linalg.det(R) < 0
    ):
        raise ValueError("local_from_asset must have positive uniform scale")
    G0 = _group_transforms(annotation, values)
    n = len(joints)
    axes, pivots, ranges = (np.zeros((n, d), np.float32) for d in (3, 3, 2))
    parents = np.full(n, -1, np.int64)
    kinds = np.full(n, 2, np.int64)
    types = np.asarray([j["type"] == "prismatic" for j in joints], np.int64)
    for i, j in enumerate(joints):
        a = np.asarray(j.get("axis"), np.float64)
        if (
            a.shape != (3,)
            or not np.isfinite(a).all()
            or not np.isclose(np.linalg.norm(a), 1, atol=1e-3)
        ):
            raise UnusableArticulation("missing/non-unit joint axis")
        parent = G0[j["parent_group"]]
        axes[i] = R @ parent[:3, :3] @ a
        axes[i] /= np.linalg.norm(axes[i])
        if j["type"] == "revolute":
            p = np.asarray(j.get("pivot"), np.float64)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise UnusableArticulation("missing rotation pivot")
            pivots[i] = _transform(_transform(p[None], parent), H)[0]
        anc = ancestors(j["parent_group"])
        parents[i] = anc[0] if anc else -1
        bounds = j.get("range")
        if bounds is not None:
            bounds = np.asarray(bounds, np.float64)
            if (
                bounds.shape != (2,)
                or not np.isfinite(bounds).all()
                or bounds[1] < bounds[0]
            ):
                raise UnusableArticulation("invalid finite joint range")
            ranges[i] = (bounds - float(values.get(j["joint_id"], 0.0))) * (
                alpha if types[i] else 1.0
            )
            kinds[i] = 0
        elif j.get("unbounded") is True:
            kinds[i] = 1
    masks = np.zeros((len(parts), n), bool)
    owners = np.full(len(parts), -1, np.int64)
    for i, part in enumerate(parts):
        anc = ancestors(part["rigid_group_id"])
        masks[i, anc] = True
        if anc:
            owners[i] = anc[0]
    return Articulation(
        [j["joint_id"] for j in joints],
        types,
        axes,
        pivots,
        ranges,
        kinds,
        parents,
        masks,
        owners,
    )


def pose_part_vertices(vertices, vertex_parts, annotation, values):
    """Apply authored state once, retaining original topology and part labels."""
    output = np.asarray(vertices, np.float64).copy()
    groups = _group_transforms(annotation, values)
    for p, part in enumerate(annotation["parts"]):
        take = np.asarray(vertex_parts) == p
        output[take] = _transform(
            output[take], groups.get(part.get("rigid_group_id"), np.eye(4))
        )
    return output


def controller_depths(parents):
    parents = np.asarray(parents, np.int64)
    result = np.zeros(len(parents), np.int64)

    def depth(i, visiting):
        if i in visiting or parents[i] >= len(parents) or parents[i] < -1:
            raise ValueError("invalid/cyclic controller parents")
        if result[i]:
            return int(result[i])
        result[i] = (
            1 if parents[i] == -1 else depth(int(parents[i]), visiting | {i}) + 1
        )
        return int(result[i])

    for i in range(len(parents)):
        depth(i, set())
    return result


def owners_from_masks(masks, parents, *, threshold=0.5):
    masks = np.asarray(masks)
    if masks.shape[-1] == 0:
        return np.full(masks.shape[:-1], -1, np.int64)
    depths = controller_depths(parents)
    scores = np.where(masks >= threshold, depths + 0.1 * masks, -1.0)
    return np.where(scores.max(-1) >= 0, scores.argmax(-1), -1).astype(np.int64)


def influence_from_owners(owners, parents):
    owners = np.asarray(owners, np.int64)
    controller_depths(parents)
    result = np.zeros((*owners.shape, len(parents)), bool)
    for i in range(len(parents)):
        node = i
        while node >= 0:
            result[..., node] |= owners == i
            node = int(parents[node])
    return result


def articulate_points(points, owners, types, axes, pivots, parents, deltas):
    """Apply each owner's full FK transform once; points stay rigid."""
    controller_depths(parents)
    transforms = {}

    def resolve(i):
        if i not in transforms:
            S = _motion(
                {
                    "type": "prismatic" if types[i] else "revolute",
                    "axis": axes[i],
                    "pivot": pivots[i],
                },
                float(deltas[i]),
            )
            transforms[i] = (
                np.eye(4) if parents[i] < 0 else resolve(int(parents[i]))
            ) @ S
        return transforms[i]

    output = np.asarray(points, np.float64).copy()
    for i in range(len(parents)):
        take = np.asarray(owners) == i
        output[take] = _transform(output[take], resolve(i))
    return output


def project_surface_labels(
    points, vertices, faces, face_parts, rig: Articulation, *, max_distance=0.012,
    nthreads=4,
):
    """Project all points with one Open3D CPU BVH and batched closest query.

    Triangle indices retain the supplied face order. Coincident/equidistant
    surfaces use Open3D's attribution, which can differ from trimesh's. Limit
    BVH threads per rank to avoid oversubscribing a distributed training host.
    """
    points = np.asarray(points, dtype=np.float64)
    if not points.size:
        return (
            np.empty((0, len(rig)), dtype=np.float32),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.float64),
        )
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("surface query points must be finite [N,3] coordinates")
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("surface vertices must be nonempty finite [V,3] coordinates")
    if (
        faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
        or faces.min() < 0 or faces.max() >= len(vertices)
    ):
        raise ValueError("surface faces must be nonempty valid [F,3] vertex indices")

    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=nthreads)
    scene.add_triangles(
        o3d.core.Tensor(vertices),
        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)),
    )
    closest = scene.compute_closest_points(
        o3d.core.Tensor(np.ascontiguousarray(points, dtype=np.float32)),
        nthreads=nthreads,
    )
    ids = closest["primitive_ids"].numpy().astype(np.int64)
    if (ids >= len(faces)).any():
        raise RuntimeError("Open3D returned no closest triangle for a surface query")
    # Keep the original query precision when applying the inclusive distance
    # gate; Open3D accepts only Float32 geometry and query tensors.
    distance = np.linalg.norm(points - closest["points"].numpy(), axis=1)
    parts = np.asarray(face_parts)[ids]
    valid = np.isfinite(distance) & (distance <= max_distance)
    return rig.part_influence[parts].astype(np.float32), valid, distance
