"""Support-aware placement, hierarchy-preserving settling and guarded repairs."""

from copy import deepcopy
import io
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from .placement import LIMITS, optimize, pose_matrix, rotation_limit, translation_limit, unpack_pose


def place(data, forest, baseline, hulls, *, initial_poses=None, hold_indices=()):
    arch = data["architecture"]
    poses, matrices, details = optimize(
        data["meshes"],
        hulls,
        forest["nodes"],
        baseline["policy"],
        trimesh.Trimesh(arch["vertices"], arch["faces"], process=False),
        data["length"],
        records=data["records"],
        initial_poses=initial_poses,
        hold_indices=hold_indices,
    )
    return dict(
        poses=poses,
        matrices=[m.tolist() for m in matrices],
        policy=deepcopy(baseline["policy"]),
    ), details


def settle(data, forest, job, physics, trajectory, hulls, *, carry_with_parent=True, retain_stable=True):
    with np.load(io.BytesIO(trajectory)) as npz:
        tr = {k: npz[k] for k in npz.files}
    t = int(np.argmin(abs(tr["times"] - 5.0)))
    lookup = {o["index"]: k for k, o in enumerate(physics["objects"])}
    cooking = {h["index"]: h["hulls"] for h in hulls}
    poses = deepcopy(job["poses"])
    accepted, rejected, stable_retained = [], [], []
    for i, pose in enumerate(poses):
        if i not in lookup or i in job["policy"]["mounts"]:
            continue
        k = lookup[i]
        if retain_stable and physics['objects'][k].get('stable', False):
            stable_retained.append(i)
            continue
        p, q = tr["positions"][t, k], tr["quaternions_wxyz"][t, k]
        v = data["meshes"][i]["vertices"]
        center = (v.min(0) + v.max(0)) / 2
        r = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
        budget = translation_limit(data['length'],np.ptp(v,axis=0),data['records'][i]['category'])
        reason = None
        if np.linalg.norm(p - center) > budget:
            reason = "translation budget"
        else:
            angle_limit = np.deg2rad(rotation_limit(data['records'][i]['category'],np.ptp(v,axis=0)))
            rv=Rotation.from_matrix(r).as_rotvec()
            if np.linalg.norm(rv)>angle_limit:
                if np.linalg.norm(rv)-angle_limit < np.deg2rad(2):
                    r=Rotation.from_rotvec(rv*angle_limit/np.linalg.norm(rv)*.99999).as_matrix()
                    quat=Rotation.from_matrix(r).as_quat();q=np.r_[quat[3],quat[:3]]
                else:reason='rotation budget'
        parent = forest["nodes"][i]["parent"]
        if isinstance(parent, int) and parent in lookup:
            oldp, oldr, _ = unpack_pose(job["poses"][parent])
            newp = tr["positions"][t, lookup[parent]]
            pq = tr["quaternions_wxyz"][t, lookup[parent]]
            newr = Rotation.from_quat(np.r_[pq[1:], pq[0]]).as_matrix()
            childp, childr, childs = unpack_pose(job["poses"][i])
            cv = (
                np.concatenate([np.asarray(h["vertices"]) for h in cooking[i]]) * childs
            )
            old_bottom = np.min(((cv @ childr.T + childp - oldp) @ oldr)[:, 2])
            new_bottom = np.min(((cv @ r.T + p - newp) @ newr)[:, 2])
            if abs(new_bottom - old_bottom) > min(
                0.25 * data["length"], 0.25 * np.linalg.norm(np.ptp(v, axis=0))
            ):
                reason = "left original support compartment"
        if reason:
            rejected.append(dict(index=i, reason=reason))
        else:
            pose.update(position=p.tolist(), quaternion_wxyz=q.tolist())
            accepted.append(i)
    carried = []
    if carry_with_parent:
        accepted_set = set(accepted)
        resolved = set()

        def bounded(i, p, r):
            v = data['meshes'][i]['vertices']
            center = (v.min(0) + v.max(0)) / 2
            budget = translation_limit(data['length'],np.ptp(v,axis=0),data['records'][i]['category'])
            return (np.linalg.norm(p-center) <= budget
                    and Rotation.from_matrix(r).magnitude() <= np.deg2rad(rotation_limit(data['records'][i]['category'],np.ptp(v,axis=0))))

        def carry(i):
            if i in resolved:
                return
            parent = forest['nodes'][i]['parent']
            if isinstance(parent, int) and parent in lookup and i not in job['policy']['mounts']:
                carry(parent)
                target_p, target_r, _ = unpack_pose(poses[parent])
                if i in accepted_set:
                    ref_p = tr['positions'][t, lookup[parent]]
                    q = tr['quaternions_wxyz'][t, lookup[parent]]
                    ref_r = Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
                    child_p, child_r, _ = unpack_pose(poses[i])
                else:
                    ref_p, ref_r, _ = unpack_pose(job['poses'][parent])
                    child_p, child_r, _ = unpack_pose(job['poses'][i])
                delta_r = target_r @ ref_r.T
                p = target_p + delta_r @ (child_p-ref_p)
                r = delta_r @ child_r
                if bounded(i, p, r):
                    q = Rotation.from_matrix(r).as_quat()
                    poses[i].update(position=p.tolist(),quaternion_wxyz=np.r_[q[3],q[:3]].tolist())
                    if i not in accepted_set:
                        carried.append(i)
            resolved.add(i)

        for i in range(len(poses)):
            carry(i)
    result = deepcopy(job)
    result["poses"] = poses
    result["matrices"] = [
        pose_matrix(
            (m["vertices"].min(0) + m["vertices"].max(0)) / 2, *unpack_pose(p)
        ).tolist()
        for m, p in zip(data["meshes"], poses)
    ]
    return result, dict(accepted=accepted, rejected=rejected, parent_carried=carried, stable_retained=stable_retained)


def rank(physics):
    evaluated = physics["evaluated_objects"]
    free = [o for o in evaluated if not o["anchored"]]
    return (
        sum(o["stable"] for o in evaluated),
        -sum(o["fallen"] for o in free),
        sum(o["stable"] for o in physics["objects"]),
        -float(np.mean([o["max_drift_over_length"] for o in free])) if free else 0.0,
    )


def choose(results):
    nfall = sum(
        o["fallen"]
        for o in results["baseline"]["evaluated_objects"]
        if not o["anchored"]
    )
    eligible = [
        (name, p)
        for name, p in results.items()
        if sum(o["fallen"] for o in p["evaluated_objects"] if not o["anchored"])
        <= nfall
    ]
    return max(eligible, key=lambda pair: rank(pair[1]))[0]


def choose_repair(results, previous):
    """A repair must preserve both stable count and fall count of its incumbent."""
    reference = results[previous]
    stable = sum(o['stable'] for o in reference['evaluated_objects'])
    fallen = sum(o['fallen'] for o in reference['evaluated_objects'] if not o['anchored'])
    eligible = [(name, p) for name, p in results.items()
                if sum(o['stable'] for o in p['evaluated_objects']) >= stable
                and sum(o['fallen'] for o in p['evaluated_objects'] if not o['anchored']) <= fallen]
    return max(eligible, key=lambda pair: rank(pair[1]))[0]


def sufficiently_still(physics):
    return (
        all(o["stable"] for o in physics["objects"])
        and max(o["max_drift_over_length"] for o in physics["objects"]) < 0.002
        and max(o["max_rotation_deg"] for o in physics["objects"]) < 0.5
    )
