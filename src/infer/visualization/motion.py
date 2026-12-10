"""Motion in rig space, followed by the exact optimized world affine."""

import numpy as np
from multi_view_trellisv2_common.art import _transform
from multi_view_trellisv2_common.articulation import articulate_points


def endpoints(rig):
    values = []
    status = rig.get("range_status", [""] * len(rig["types"]))
    for kind, limits, limit_kind, range_status in zip(rig["types"], rig["ranges"], rig["limit_kind"], status):
        cap = 0.25 if kind else np.pi / 2
        if range_status == "estimate" and np.isfinite(limits).all():
            lo, hi = limits
            values.append(hi if abs(hi) >= abs(lo) else lo)
        elif limit_kind == 0:
            lo, hi = limits
            value = hi if abs(hi) >= abs(lo) else lo
            values.append(np.clip(value, -cap, cap))
        else:
            values.append(0.08 if kind else 0.6)
    return np.asarray(values)


def posed(points, owners, rig, asset_from_local, delta_world, phase):
    local = articulate_points(
        points,
        owners,
        rig["types"],
        rig["axes"],
        rig["pivots"],
        rig["parents"],
        endpoints(rig) * phase,
    )
    return _transform(_transform(local, asset_from_local), delta_world)


def phase(frame, count):
    # Closed → open → closed, every controller simultaneously; periodic endpoint.
    return 0.5 - 0.5 * np.cos(2 * np.pi * frame / count)


def canonical_frame(frame, count):
    """The return trip has exactly the same pose, lights and camera."""
    return min(frame, count - frame)


def owner_matrix(rig, owner, value):
    """Recover one rigid part's matrix through the authoritative common FK."""
    if owner < 0 or rig is None:
        return np.eye(4)
    basis = np.vstack((np.zeros((1, 3)), np.eye(3)))
    moved = articulate_points(
        basis,
        np.full(4, owner),
        rig["types"],
        rig["axes"],
        rig["pivots"],
        rig["parents"],
        endpoints(rig) * value,
    )
    matrix = np.eye(4)
    matrix[:3, 3] = moved[0]
    matrix[:3, :3] = (moved[1:] - moved[0]).T
    return matrix


def art_world_frames(scene_motion, value):
    """Update native attachments, so items in a moving drawer follow it."""
    from multi_view_trellisv2_common.art import _group_transforms

    records = scene_motion["objects"]
    memo = {}
    visiting = set()

    def world(key):
        if key in visiting:
            raise ValueError("Cyclic native scene attachments")
        if key not in memo:
            visiting.add(key)
            row = records[key]
            attachment = row.get("attachment")
            if attachment:
                parent = records[attachment["parent_id"]]
                values = dict(parent.get("joint_values") or {})
                for joint, delta in parent.get("animation_deltas", {}).items():
                    values[joint] = float(values.get(joint, 0)) + float(delta) * value
                groups = _group_transforms(parent["annotation"], values)
                memo[key] = (
                    world(attachment["parent_id"])
                    @ groups[attachment["group_id"]]
                    @ np.asarray(attachment["local_transform"])
                )
            else:
                memo[key] = np.asarray(row["transform"])
            visiting.remove(key)
        return memo[key]

    return {key: world(key) for key in records}
