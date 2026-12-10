"""Expanded trust regions, real cooked support faces, collision-aware placement.

Reference foreground geometry, reference support IDs, and IoU never enter this
solver. Parent surfaces are PhysX's actual convex decomposition of generated
meshes, including the interior shelf faces of containing objects.
"""

from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh
from .geometry import architecture_planes

LIMITS = dict(
    translation_over_L=0.6,
    translation_over_object_diagonal=0.8,
    rotation_deg=25.0,
    loose_rotation_deg=110.0,
    scale_min=0.8,
    scale_max=1.2,
)


def rotation_limit(category, extents=None):
    # Loose irregular props can need a different resting face. Furniture keeps
    # a smaller angular region so a fallen cabinet is not accepted as a fix.
    if (extents is not None and str(category).lower() == 'food'
            and np.min(extents)/max(np.max(extents),1.0e-12) < .12):
        return 180.0
    thin_prop = (extents is not None and str(category).lower() in {'box','book','picture','unknown'}
                 and np.min(extents)/max(np.max(extents),1.0e-12) < .04)
    return (
        LIMITS["loose_rotation_deg"]
        if thin_prop or str(category).lower()
        in {"food", "book", "utensil", "knife", "towel", "pan", "plate"}
        else LIMITS["rotation_deg"]
    )


def translation_limit(length, extents, category):
    """A thin prop turning onto its broad face must be able to lower its COM."""
    diagonal = np.linalg.norm(extents)
    aspect = np.min(extents)/max(np.max(extents),1.0e-12)
    thin = ((str(category).lower()=='food' and aspect<.12)
            or (str(category).lower() in {'box','book','picture','unknown'} and aspect<.04))
    return .8*diagonal if thin else min(LIMITS['translation_over_L']*length,LIMITS['translation_over_object_diagonal']*diagonal)


def pose_matrix(center, position, rotation, scale):
    linear = rotation @ np.diag(scale)
    m = np.eye(4)
    m[:3, :3] = linear
    m[:3, 3] = position - linear @ center
    return m


def unpack_pose(p):
    q = np.asarray(p["quaternion_wxyz"])
    r = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    return np.asarray(p["position"]), r, np.asarray(p["scale_xyz"])


def identity_pose(center):
    return dict(
        position=np.asarray(center).tolist(),
        quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
        scale_xyz=[1.0, 1.0, 1.0],
    )


def world_hulls(cooked, pose):
    position, r, scale = unpack_pose(pose)
    linear = r @ np.diag(scale)
    inv = np.linalg.inv(linear)
    result = []
    for h in cooked:
        vertices = np.asarray(h["vertices"]) @ linear.T + position
        planes = np.asarray([p["plane"] for p in h["polygons"]])
        norm = planes[:, :3] @ inv
        length = np.linalg.norm(norm, axis=1)
        offset = planes[:, 3] - norm @ position
        norm /= length[:, None]
        offset /= length
        result.append(
            dict(
                vertices=vertices,
                normals=norm,
                offset=offset,
                polygons=h["polygons"],
                indices=np.asarray(h["indices"]),
                bounds=np.array([vertices.min(0), vertices.max(0)]),
            )
        )
    return result


def separating_gap(vertices, axes, obstacle):
    """Sufficient convex separation along obstacle faces and child body axes.

    Omitting cross-edge axes is conservative: it may reject a free placement,
    but cannot accept two convex volumes that actually intersect.
    """
    n = obstacle["normals"]
    gap = float(np.max(np.min(vertices @ n.T, axis=0) + obstacle["offset"]))
    a = vertices @ axes
    b = obstacle["vertices"] @ axes
    return max(
        gap,
        float(np.max(np.minimum(a.max(0) - b.min(0), b.max(0) - a.min(0)) * (-1.0))),
    )


def prepare_obstacles(obstacles):
    """Pack the exact same SAT constraints for batched NumPy evaluation."""
    if not obstacles:
        return None
    return dict(
        normals=np.concatenate([h["normals"] for h in obstacles]),
        offsets=np.concatenate([h["offset"] for h in obstacles]),
        vertices=np.concatenate([h["vertices"] for h in obstacles]),
        face_starts=np.r_[0, np.cumsum([len(h["normals"]) for h in obstacles])[:-1]],
        vertex_starts=np.r_[0, np.cumsum([len(h["vertices"]) for h in obstacles])[:-1]],
    )


def separating_gaps(vertices, axes, packed):
    if packed is None:
        return np.empty(0)
    face_values = np.min(vertices @ packed["normals"].T, axis=0) + packed["offsets"]
    face_gaps = np.maximum.reduceat(face_values, packed["face_starts"])
    a = vertices @ axes
    b = packed["vertices"] @ axes
    low = np.minimum.reduceat(b, packed["vertex_starts"], axis=0)
    high = np.maximum.reduceat(b, packed["vertex_starts"], axis=0)
    body_gaps = np.max(-np.minimum(a.max(0) - low, high - a.min(0)), axis=1)
    return np.maximum(face_gaps, body_gaps)


def support_faces(hulls, length):
    """Merge coplanar facets, including a shelf tilted away from world XY."""
    facets = []
    pitch = max(0.003 * length, 1.0e-5)
    for h in hulls:
        for k, p in enumerate(h["polygons"]):
            n = h["normals"][k]
            if n[2] < 0.96:
                continue
            ids = h["indices"][p["start"] : p["start"] + p["count"]]
            v = h["vertices"][ids]
            area = float(np.linalg.norm(np.cross(v, np.roll(v, -1, axis=0)).sum(0)) / 2)
            if area > length**2 * 1.0e-9:
                facets.append((area, v, n, h["offset"][k]))
    groups = []
    cosine = np.cos(np.deg2rad(3.0))
    for area, v, n, d in sorted(facets, key=lambda item: -item[0]):
        center = v.mean(0)
        group = next((g for g in groups
                      if n @ g['normal'] >= cosine
                      and abs(center @ g['normal'] + g['offset']) <= pitch
                      and abs(g['center'] @ n + d) <= pitch), None)
        if group is None:
            groups.append(dict(normal=n, offset=d, center=center, points=[v]))
        else:
            group['points'].append(v)
    result = []
    for group in groups:
        points = np.concatenate(group['points'])
        xy = points[:, :2]
        try:
            boundary = ConvexHull(xy)
        except Exception:
            continue
        n = group['normal']
        d = group['offset']
        result.append(
            dict(
                normal=n,
                offset=d,
                xy_equations=boundary.equations,
                xy_center=xy[boundary.vertices].mean(0),
                z=float(points[:, 2].mean()),
                area=boundary.volume,
            )
        )
    return result


def bottom_orientation(points, max_angle, center_of_mass=None):
    """Largest low convex face near horizontal, preserving yaw."""
    try:
        hull = ConvexHull(points)
    except Exception:
        return np.eye(3)
    tri = points[hull.simplices]
    area = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        / 2
    )
    candidates = []
    low = points[:, 2].min()
    height = np.ptp(points[:, 2])
    center_of_mass = np.asarray(points.mean(0) if center_of_mass is None else center_of_mass)
    for n, ar, c in zip(hull.equations[:, :3], area, tri.mean(1)):
        if n[2] > -np.cos(max_angle) or (max_angle < np.deg2rad(45) and c[2] > low + 0.12 * max(height, 1.0e-5)):
            continue
        angle = np.arccos(np.clip(-n[2], -1, 1))
        axis = np.cross(n, [0, 0, -1.0])
        r = Rotation.from_rotvec(
            axis / max(np.linalg.norm(axis), 1.0e-12) * angle
        ).as_matrix()
        q = points @ r.T
        bottom = q[q[:, 2] < q[:, 2].min() + 0.003 * max(height, 0.1)]
        try:
            support = ConvexHull(bottom[:, :2])
            footprint = support.volume
            com = center_of_mass @ r.T
            outside = max(float(np.max(support.equations[:,:2] @ com[:2] + support.equations[:,2])),0.)
        except Exception:
            footprint = 0.0
            outside = float(np.ptp(points,axis=0).max())
        score = footprint + ar * 0.1 - angle * 0.001 - outside * max(height,.01) * 10
        candidates.append((score, r))
    return max(candidates, key=lambda x: x[0])[1] if candidates else np.eye(3)


def cooked_center_of_mass(hulls):
    """Volume-weighted COM of the same convex shapes used by PhysX."""
    total = 0.0
    moment = np.zeros(3)
    for hull in hulls:
        v = np.asarray(hull['vertices'],float)
        try:
            faces = ConvexHull(v).simplices
        except Exception:
            continue
        ref = v.mean(0)
        tri = v[faces]
        volume = np.abs(np.einsum('ij,ij->i',tri[:,0]-ref,np.cross(tri[:,1]-ref,tri[:,2]-ref))) / 6
        total += volume.sum()
        moment += np.sum(volume[:,None]*(tri.sum(1)+ref)/4,axis=0)
    return moment/total if total>1.0e-15 else np.zeros(3)


def align_up(normal):
    """Smallest world rotation taking +Z to a support normal."""
    n=np.asarray(normal,float);n=n/np.linalg.norm(n)
    axis=np.cross([0.,0.,1.],n)
    angle=np.arccos(np.clip(n[2],-1,1))
    return Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1.0e-12)*angle).as_matrix()


def optimize(
    meshes,
    cooking,
    nodes,
    policy,
    architecture,
    length,
    *,
    iterations=100,
    records=None,
    initial_poses=None,
    hold_indices=(),
):
    start = time.perf_counter()
    n = len(meshes)
    removed = set(policy["removed"])
    mounted = set(policy["mounts"])
    centers = [(m["vertices"].min(0) + m["vertices"].max(0)) / 2 for m in meshes]
    extents = [np.ptp(m["vertices"], axis=0) for m in meshes]
    tlimits = [
        translation_limit(length,e,records[i]['category'] if records else '')
        for i,e in enumerate(extents)
    ]
    plane = architecture_planes(architecture, length)
    poses = (deepcopy(initial_poses) if initial_poses is not None
             else [identity_pose(c) for c in centers])
    held = set(hold_indices)
    cooked = {x["index"]: x["hulls"] for x in cooking}
    convex = []
    centers_of_mass = []
    for i, m in enumerate(meshes):
        # Optimize the collision shape PhysX actually simulates. Voxel-based
        # decomposition can extend beyond the visible source mesh, especially
        # at thin shelves and rounded bottle bottoms.
        v = (
            np.concatenate([np.asarray(h["vertices"]) for h in cooked[i]])
            if i in cooked
            else np.asarray(m["vertices"]) - centers[i]
        )
        try:
            v = v[ConvexHull(v).vertices]
        except Exception:
            pass
        convex.append(v)
        centers_of_mass.append(cooked_center_of_mass(cooked.get(i, [])))
    # Parent-first; larger siblings are placed first so small props can yield.
    children = {i: [] for i in range(n)}
    roots = []
    for i, node in enumerate(nodes):
        if isinstance(node["parent"], int) and node["parent"] not in removed:
            children[node["parent"]].append(i)
        else:
            roots.append(i)
    order = []
    seen = set()

    def visit(i):
        if i in seen:
            return
        seen.add(i)
        order.append(i)
        for j in sorted(children[i], key=lambda j: -np.prod(extents[j])):
            visit(j)

    for i in sorted(roots, key=lambda i: -np.prod(extents[i])):
        visit(i)
    for i in range(n):
        visit(i)
    # Retained stable props must already obstruct a repair, even if their
    # normal size ordering would visit them after the object being repaired.
    placed = {i: world_hulls(cooked[i], poses[i]) for i in held if i not in removed}
    envelopes = {}
    reports = []
    floor_xy = np.array(
        [
            [architecture.bounds[0, 0], architecture.bounds[0, 1]],
            [architecture.bounds[1, 0], architecture.bounds[0, 1]],
            [architecture.bounds[1, 0], architecture.bounds[1, 1]],
            [architecture.bounds[0, 0], architecture.bounds[1, 1]],
        ]
    )
    floor_face = dict(
        normal=np.array([0.0, 0.0, 1.0]),
        offset=-plane["floor_z"],
        xy_equations=ConvexHull(floor_xy).equations,
        xy_center=floor_xy.mean(0),
        z=plane["floor_z"],
        area=np.prod(architecture.extents[:2]),
    )
    for i in order:
        if i in removed:
            continue
        if i in held:
            placed[i] = world_hulls(cooked[i], poses[i])
            reports.append(dict(index=i, status="settled support pose retained; dynamic in validation"))
            continue
        if i in mounted:
            placed[i] = world_hulls(cooked[i], poses[i])
            reports.append(dict(index=i, status="D3 installation fixed"))
            continue
        node = nodes[i]
        parent = node["parent"]
        v = convex[i]
        center = centers[i]
        budget = tlimits[i]
        max_angle = np.deg2rad(
            rotation_limit(records[i]["category"], extents[i])
            if records
            else LIMITS["rotation_deg"]
        )
        initial_position = center.copy()
        initial_r = np.eye(3)
        if isinstance(parent, int) and parent in placed:
            pp, pr, ps = unpack_pose(poses[parent])
            initial_position = pp + (center - centers[parent]) * ps @ pr.T
            initial_r = pr @ bottom_orientation(v, max_angle)
            faces = support_faces(placed[parent], length)
        elif parent == "floor" or (
            parent == "unresolved"
            and abs(meshes[i]["vertices"][:, 2].min() - plane["floor_z"]) < budget
        ):
            faces = [floor_face]
            initial_r = bottom_orientation(v, max_angle)
        else:
            placed[i] = world_hulls(cooked[i], poses[i])
            reports.append(dict(index=i, status="no reliable support; retain"))
            continue
        target_bottom = initial_position[2] + (v @ initial_r.T)[:, 2].min()
        faces = [f for f in faces if abs(f["z"] - target_bottom) <= budget * 1.3]

        def rank(f):
            xy_distance = max(
                float(
                    np.max(
                        f["xy_equations"][:, :2] @ initial_position[:2]
                        + f["xy_equations"][:, 2]
                    )
                ),
                0.0,
            )
            return abs(f["z"] - target_bottom) + 2 * xy_distance

        faces = sorted(faces, key=rank)[:4]
        if not faces:
            placed[i] = world_hulls(cooked[i], poses[i])
            reports.append(dict(index=i, status="no support in expanded range"))
            continue
        near_low = center - extents[i] / 2 - budget
        near_high = center + extents[i] / 2 + budget
        obstacles = []
        for j, hs in placed.items():
            if j in removed:
                continue
            if isinstance(parent, int) and j != parent and nodes[j]["parent"] == parent:
                if j not in envelopes:
                    points = np.concatenate([h["vertices"] for h in hs])
                    cv = ConvexHull(points)
                    envelopes[j] = [
                        dict(
                            vertices=points[cv.vertices],
                            normals=cv.equations[:, :3],
                            offset=cv.equations[:, 3],
                            bounds=np.array([points.min(0), points.max(0)]),
                        )
                    ]
                hs = envelopes[j]
            for h in hs:
                if np.all(h["bounds"][1] >= near_low) and np.all(
                    h["bounds"][0] <= near_high
                ):
                    obstacles.append(h)
        packed_obstacles = prepare_obstacles(obstacles)
        best = None
        attempts = 0
        for face in faces:
            # The generated shelf is already tilted in source coordinates.
            # Its pose rotation alone is therefore not its support normal.
            support_r = align_up(face['normal']) @ bottom_orientation(v,max_angle,centers_of_mass[i])
            upright_r = align_up(face['normal']) @ bottom_orientation(v,min(max_angle,np.deg2rad(25)),centers_of_mass[i])
            starts = [(support_r,0.,s) for s in [1.,.9,.8]]
            if max_angle > np.deg2rad(45):
                starts = [(upright_r,yaw,s) for yaw in [0.,15.,-15.] for s in [1.,.9,.8]] + starts
                starts += [(support_r,yaw,s) for yaw in [30.,-30.,60.,-60.,90.,-90.] for s in [1.,.9,.8]]
            for base_r, yaw, scale0 in starts:
                # Floor furniture never shrinks just to remove a gravity gap.
                if parent == "floor" and scale0 != 1.0:
                    continue
                local_bottom_normal = base_r.T @ (-face['normal'])
                trial_r = Rotation.from_rotvec(face['normal']*np.deg2rad(yaw)).as_matrix() @ base_r
                r0 = Rotation.from_matrix(trial_r).as_rotvec()
                if np.linalg.norm(r0) > max_angle:
                    r0 *= max_angle / np.linalg.norm(r0)
                x0 = np.r_[
                    (initial_position - center) / budget,
                    r0 / max_angle,
                    np.full(3, scale0),
                ]
                x0[:3] = np.clip(x0[:3], -0.98, 0.98)
                if np.linalg.norm(x0[:3]) > 0.98:
                    x0[:3] *= 0.98 / np.linalg.norm(x0[:3])
                x0[3:6] = np.clip(x0[3:6], -0.99, 0.99)
                normal = face["normal"]
                offset = face["offset"]
                xy_eq = face["xy_equations"]
                margin = min(0.025 * min(extents[i][:2]), 0.01 * length)
                clearance = 0.0001 * length
                cache = {}

                def evaluate(x):
                    key = x.tobytes()
                    if key in cache:
                        return cache[key]
                    r = Rotation.from_rotvec(x[3:6] * max_angle).as_matrix()
                    s = x[6:9].copy()
                    p = center + x[:3] * budget
                    points = (v * s) @ r.T + p
                    contact = (
                        float(np.min(points @ normal + offset)) - clearance
                    ) / length
                    com = (centers_of_mass[i]*s) @ r.T + p
                    support = -(xy_eq[:, :2] @ com[:2] + xy_eq[:, 2] + margin) / length
                    bottom_n = r @ (local_bottom_normal/s)
                    bottom_n /= np.linalg.norm(bottom_n)
                    flat_contact = (-bottom_n @ normal - np.cos(np.deg2rad(1.0))) / (np.sin(np.deg2rad(1.0))*max_angle)
                    separation = (
                        separating_gaps(points, r, packed_obstacles) / length + 0.00015
                    )
                    inequalities = np.r_[
                        1.0 - np.linalg.norm(x[:3]),
                        1.0 - np.linalg.norm(x[3:6]),
                        flat_contact,
                        support,
                        separation,
                    ]
                    # Strong shape/rotation priors within a much larger hard region.
                    cost = float(
                        0.06 * np.sum(x[:3] ** 2)
                        + 0.12 * np.sum((x[3:6] - r0 / max_angle) ** 2)
                        + 0.02 * np.sum(x[3:6] ** 2)
                        + 0.18 * np.sum(((s - 1) / 0.2) ** 2)
                    )
                    value = (contact, inequalities, cost, points, r, p, s)
                    if len(cache) >= 2048:
                        cache.clear()
                    cache[key] = value
                    return value

                # Place the lowest support point exactly on the selected real plane.
                contact = evaluate(x0)[0]
                x0[2] -= contact * length / max(normal[2] * budget, 1.0e-9)
                x0[:3] = np.clip(x0[:3], -0.999, 0.999)
                bounds = [(-1.0, 1.0)] * 6 + [
                    (LIMITS["scale_min"], LIMITS["scale_max"])
                ] * 3
                result = minimize(
                    lambda x: evaluate(x)[2],
                    x0,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=[
                        dict(type="eq", fun=lambda x: evaluate(x)[0]),
                        dict(type="ineq", fun=lambda x: evaluate(x)[1]),
                    ],
                    options=dict(
                        maxiter=iterations, ftol=1.0e-8, eps=2.0e-5, disp=False
                    ),
                )
                contact, ineq, cost, points, r, p, s = evaluate(result.x)
                violation = abs(contact) + float(np.maximum(-ineq, 0).sum())
                score = 10000 * violation + cost
                attempts += 1
                if best is None or score < best[0]:
                    best = (score, violation, cost, p, r, s, result, face["z"])
                if violation < 0.0003 and cost < 0.03:
                    break
            if best and best[1] < 0.0003 and best[2] < 0.03:
                break
        if best and best[1] < 0.015:
            _, violation, cost, p, r, s, result, z = best
            # Hard limits are checked after the numerical solve as well.
            if (
                np.linalg.norm(p - center) <= budget * 1.001
                and np.linalg.norm(Rotation.from_matrix(r).as_rotvec())
                <= max_angle * 1.001
            ):
                q = Rotation.from_matrix(r).as_quat()
                poses[i] = dict(
                    position=p.tolist(),
                    quaternion_wxyz=np.r_[q[3], q[:3]].tolist(),
                    scale_xyz=s.tolist(),
                )
            reports.append(
                dict(
                    index=i,
                    status="placed",
                    support_z=z,
                    violation=violation,
                    cost=cost,
                    attempts=attempts,
                    solver_success=bool(result.success),
                )
            )
        else:
            reports.append(
                dict(
                    index=i,
                    status="no feasible bounded contact",
                    violation=None if not best else best[1],
                    attempts=attempts,
                )
            )
        placed[i] = world_hulls(cooked[i], poses[i])
    matrices = [pose_matrix(c, *unpack_pose(p)) for c, p in zip(centers, poses)]
    return (
        poses,
        matrices,
        dict(
            limits=LIMITS,
            objects=reports,
            seconds=time.perf_counter() - start,
            method="parent-first cooked-convex separation and support-polygon constrained 9DOF SLSQP",
        ),
    )
