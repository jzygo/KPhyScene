"""Input camera replay and an object-visibility-ranked overview."""

import numpy as np
import trimesh
from pipeline.rendering.camera import camera_to_world_render


def look_at(eye, center):
    forward = np.asarray(center) - np.asarray(eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([right, up, -forward])
    matrix[:3, 3] = eye
    return matrix


def transformed_meshes(data, job):
    keep = [i for i in range(len(data["meshes"])) if i not in job["policy"]["removed"]]
    result = []
    for i in keep:
        source = data["meshes"][i]
        matrix = np.asarray(job["matrices"][i])
        result.append(
            dict(
                index=i,
                vertices=source["vertices"] @ matrix[:3, :3].T + matrix[:3, 3],
                faces=source["faces"],
            )
        )
    return result


def overview(before, after, evaluated_count, width=512, height=512):
    import open3d as o3d
    from scipy.spatial import ConvexHull

    # Context remains visible and simulated, but distant recovered assets
    # must not force the original objects into a tiny corner of the image.
    framing = [m for m in [*before, *after] if m["index"] < evaluated_count]
    vertices = np.concatenate([m["vertices"] for m in (framing or [*before, *after])])
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    span = max(np.linalg.norm(hi - lo), 0.01)
    # Perspective extrema occur on the convex envelope. This keeps exact
    # framing inexpensive even for many detailed meshes.
    vertices = vertices[ConvexHull(vertices).vertices]
    fx = fy = 0.85 * max(width, height)
    combined = trimesh.util.concatenate(
        [trimesh.Trimesh(m["vertices"], m["faces"], process=False) for m in after]
    )
    owners = np.concatenate([np.full(len(m["faces"]), m["index"]) for m in after])
    ray_scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    ray_scene.add_triangles(
        o3d.core.Tensor(np.asarray(combined.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(combined.faces, dtype=np.uint32)),
    )
    samples, identities = [], []
    for m in after:
        triangles = m["vertices"][m["faces"]]
        # Surface centers avoid rays grazing AABB corners or open space.
        ids = np.linspace(0, len(triangles) - 1, min(16, len(triangles))).astype(int)
        samples.extend(triangles[ids].mean(1))
        identities.extend([m["index"]] * len(ids))
    samples, identities = np.asarray(samples), np.asarray(identities)
    candidates = []
    for elevation in [25.0, 40.0, 55.0]:
        for azimuth in np.arange(0.0, 360.0, 30.0):
            a, e = np.deg2rad([azimuth, elevation])
            direction = np.array(
                [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]
            )
            pose = look_at(center + direction * span, center)
            local = (vertices - center) @ pose[:3, :3]
            # Fit both arms with a 9% margin, at the closest valid distance.
            distance = max(
                np.max(abs(local[:, 0]) * fx / (0.41 * width) + local[:, 2]),
                np.max(abs(local[:, 1]) * fy / (0.41 * height) + local[:, 2]),
                np.max(local[:, 2]) + 0.08 * span,
            )
            lower, upper = np.max(local[:, 2]) + 0.02 * span, distance
            for _ in range(28):
                midpoint = (lower + upper) / 2
                depth = midpoint - local[:, 2]
                projected = np.column_stack(
                    [fx * local[:, 0] / depth, -fy * local[:, 1] / depth]
                )
                if (
                    np.ptp(projected[:, 0]) <= 0.82 * width
                    and np.ptp(projected[:, 1]) <= 0.82 * height
                ):
                    upper = midpoint
                else:
                    lower = midpoint
            distance = upper
            depth = distance - local[:, 2]
            projected = np.column_stack(
                [fx * local[:, 0] / depth, -fy * local[:, 1] / depth]
            )
            cx, cy = (
                np.array([width, height]) / 2
                - (projected.min(0) + projected.max(0)) / 2
            )
            eye = center + direction * distance
            origins = np.broadcast_to(eye, samples.shape)
            rays = samples - eye
            ray_tensor = o3d.core.Tensor(
                np.concatenate([origins, rays], axis=1).astype(np.float32)
            )
            hit = (
                ray_scene.cast_rays(ray_tensor, nthreads=1)["primitive_ids"]
                .numpy()
                .astype(np.int64)
            )
            hit[hit == 0xFFFFFFFF] = -1
            visible = (hit >= 0) & (owners[np.maximum(hit, 0)] == identities)
            sample_camera = (samples - eye) @ pose[:3, :3]
            sample_depth = -sample_camera[:, 2]
            u = cx + fx * sample_camera[:, 0] / np.maximum(sample_depth, 1.0e-9)
            image_y = cy - fy * sample_camera[:, 1] / np.maximum(sample_depth, 1.0e-9)
            visible &= (
                (sample_depth > 0)
                & (u >= 0)
                & (u < width)
                & (image_y >= 0)
                & (image_y < height)
            )
            fractions = {
                m["index"]: float(np.mean(visible[identities == m["index"]]))
                for m in after
            }
            count = sum(
                value >= 0.10
                for index, value in fractions.items()
                if index < evaluated_count
            )
            # Main objective is number of visible original objects; auxiliary
            # support coverage and exposed surface break ties.
            score = (
                count * 10
                + sum(v >= 0.10 for v in fractions.values())
                + sum(fractions.values())
                - abs(elevation - 40) * 0.001
            )
            pose[:3, 3] = eye
            candidates.append((score, pose, count, fractions, cx, cy))
    _, matrix, count, fractions, cx, cy = max(candidates, key=lambda row: row[0])
    return dict(
        name="overview",
        matrix=matrix.tolist(),
        intrinsic=[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        width=width,
        height=height,
        cutaway=True,
        selection=dict(
            method="36 azimuth/elevation candidates; centered 82% frame fit to original objects; BVH visibility within the image",
            visible_original_objects=count,
            visible_surface_fraction=fractions,
        ),
    )


def views(data, baseline, optimized, size=512, max_input_views=0):
    first = data["frames"][0]["camera"]["resolution"]
    scale = size / max(first)
    width, height = round(first[0] * scale), round(first[1] * scale)
    result = []
    frames = data["frames"]
    if max_input_views and len(frames) > max_input_views:
        kept = {
            r["mask_id"]
            for i, r in enumerate(data["records"][: data["evaluated_count"]])
            if i not in baseline["policy"]["removed"]
        }
        selected, covered = [], set()
        remaining = list(frames)
        while remaining and len(selected) < max_input_views:

            def rank(frame):
                info = frame["camera"].get("camera_selection", {})
                visible = (
                    set(
                        info.get(
                            "useful_foreground_instance_ids",
                            info.get("visible_foreground_instance_ids", []),
                        )
                    )
                    & kept
                )
                return (
                    len(visible)
                    + 0.5 * len(visible - covered)
                    + 0.001 * info.get("quality_score", 0.0)
                )

            best = max(remaining, key=rank)
            selected.append(best)
            remaining.remove(best)
            info = best["camera"].get("camera_selection", {})
            covered.update(
                info.get(
                    "useful_foreground_instance_ids",
                    info.get("visible_foreground_instance_ids", []),
                )
            )
        frames = selected
    for frame in frames:
        camera = frame["camera"]
        w, h = camera["resolution"]
        k = np.asarray(camera["intrinsic"]).copy()
        k[0] *= width / w
        k[1] *= height / h
        result.append(
            dict(
                name=f"view_{int(frame['view_index']):04d}",
                matrix=camera_to_world_render(camera, data["subset"]).tolist(),
                intrinsic=k.tolist(),
                width=width,
                height=height,
                cutaway=False,
            )
        )
    result.append(
        overview(
            transformed_meshes(data, baseline),
            transformed_meshes(data, optimized),
            data["evaluated_count"],
            width,
            height,
        )
    )
    return result
