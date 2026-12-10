"""Orchestrate one shared preparation, two physical arms, and paired GIFs."""

import hashlib
import json
from pathlib import Path
import shutil
import traceback
import numpy as np
from .cache import Cache, scene_key
from . import legacy, scene, optimization
from .cameras import views
from .geometry import load_mesh, read_json, write_json
from .report import metrics
from .simulation import Simulator, render


def recipe_signature(config):
    digest = hashlib.sha256()
    for name in [
        "geometry",
        "scene",
        "placement",
        "relations",
        "optimization",
        "engine",
        "simulation",
        "legacy",
    ]:
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    checkpoint = Path(config["checkpoint"])
    stat = checkpoint.stat()
    digest.update(
        json.dumps(
            dict(
                checkpoint=str(checkpoint.resolve()),
                size=stat.st_size,
                mtime=stat.st_mtime_ns,
                scene_roots=config["scene_roots"],
                collision_profile=config.get('collision_profile'),
                recipe="surface-fitted-hierarchy-contact-recovery-v3",
            ),
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def import_legacy(cache, key, bundle):
    for kind in ["data", "forest", "hulls", "selection", "score"]:
        if bundle[kind] is not None:
            cache.put(key, kind, bundle[kind])
    for arm in ["baseline", "optimized"]:
        for kind, suffix in [
            ("job", ""),
            ("physics", "_physics"),
            ("trajectory", "_trajectory"),
        ]:
            cache.put(key, kind, bundle[arm + suffix], arm)


def exact_score(data, job):
    from pipeline.evaluation.metrics import box_metrics

    path = Path(data["directory"]) / "evaluation.json"
    if not path.exists():
        return None
    entries = {int(o["mask_id"]): o for o in read_json(path).get("objects", [])}
    before, after = [], []
    for i, record in enumerate(data["records"][: data["evaluated_count"]]):
        if i in job["policy"]["removed"] or record["mask_id"] not in entries:
            continue
        target = np.asarray(entries[record["mask_id"]]["gt_bounds_m"])
        bounds = np.asarray(record["full_bounds"])
        before.append(box_metrics(bounds, target)["iou_b"])
        matrix = np.asarray(job["matrices"][i])
        final = (
            bounds
            if np.allclose(matrix, np.eye(4), atol=1.0e-12)
            else load_mesh(record["source_glb"], matrix).bounds
        )
        after.append(box_metrics(final, target)["iou_b"])
    return (
        dict(
            before=float(np.mean(before)),
            after=float(np.mean(after)),
            objects=len(before),
        )
        if before
        else None
    )


def valid_gif(path):
    from PIL import Image

    try:
        with Image.open(path) as im:
            duration = 0
            for index in range(im.n_frames):
                im.seek(index)
                duration += im.info.get("duration", 0)
            return im.n_frames == 50 and duration == 5000
    except (OSError, EOFError):
        return False


def render_pair(
    data, jobs, physics, trajectories, destination, work, gpu, config, cache, key
):
    camera_version = hashlib.sha256(
        Path(__file__).with_name("cameras.py").read_bytes()
    ).hexdigest()[:12]
    camera_key = f"{config['render_size']}_{config['max_input_views']}_{camera_version}"
    cameras = cache.get(key, "views", camera_key)
    if cameras is None:
        cameras = views(
            data,
            jobs["baseline"],
            jobs["optimized"],
            config["render_size"],
            config["max_input_views"],
        )
        cache.put(key, "views", cameras, camera_key)
    stamp = hashlib.sha256((key + json.dumps(cameras, sort_keys=True)).encode())
    stamp.update(Path(__file__).with_name("rendering.py").read_bytes())
    stamp = stamp.hexdigest()
    old = (
        read_json(destination / "result.json")
        if (destination / "result.json").exists()
        else {}
    )
    filenames = [view["name"] + ".gif" for view in cameras]
    if old.get("render_signature") == stamp and all(
        valid_gif(destination / name) for name in filenames
    ):
        return cameras, filenames, stamp
    work = work / "render"
    work.mkdir(parents=True, exist_ok=True)
    keep = [o["index"] for o in physics["baseline"]["objects"]]
    if keep != [o["index"] for o in physics["optimized"]["objects"]]:
        raise RuntimeError("Baseline and optimized object sets differ")
    files = []
    for i in keep:
        path = work / f"mesh_{i}.npz"
        np.savez_compressed(path, **data["meshes"][i])
        files.append(str(path.resolve()))
    arch = work / "architecture.npz"
    np.savez_compressed(arch, **data["architecture"])
    trajectory_paths = {}
    for arm in ["baseline", "optimized"]:
        path = work / f"{arm}.npz"
        path.write_bytes(trajectories[arm])
        trajectory_paths[arm] = str(path.resolve())
    request = work / "request.json"
    write_json(
        request,
        dict(
            scene_id=data["scene_id"],
            destination=str(destination.resolve()),
            meshes=files,
            records=[data["records"][i] for i in keep],
            architecture=str(arch.resolve()),
            trajectories=trajectory_paths,
            views=cameras,
            scales={
                arm: [jobs[arm]["poses"][i]["scale_xyz"] for i in keep] for arm in jobs
            },
            mounted=physics["baseline"]["anchored_count"],
            recovered=physics["baseline"]["auxiliary_count"],
            excluded=len(jobs["baseline"]["policy"]["removed"]),
        ),
    )
    render(request, gpu, config["isaac_python"], work)
    if not all(valid_gif(destination / name) for name in filenames):
        raise RuntimeError(f"Incomplete or non-5-second GIFs: {destination}")
    for path in destination.glob("*.gif"):
        if path.name not in filenames:
            path.unlink()
    return cameras, filenames, stamp


def run_partition(items, gpu, config):
    output = Path(config["output"])
    work = output / ".work" / f"gpu_{gpu}"
    work.mkdir(parents=True, exist_ok=True)
    cache = Cache(output / ".cache.sqlite3")
    signature = recipe_signature(config)
    oracle, simulator = None, None
    results = []
    try:
        for item in items:
            destination = output / item.group / item.scene_id
            destination.mkdir(parents=True, exist_ok=True)
            try:
                key = scene_key(item.directory, signature)
                data = cache.get(key, "data")
                if data is None and config["reuse_legacy"]:
                    bundle = legacy.reuse(item.directory, config["checkpoint"])
                    if bundle is not None and bundle["baseline_physics"].get(
                        "protocol", {}
                    ).get("convex_shrink_wrap") is True:
                        import_legacy(cache, key, bundle)
                        data = bundle["data"]
                if data is None:
                    data = scene.load(item.directory, config["scene_roots"])
                    cache.put(key, "data", data)
                forest = cache.get(key, "forest")
                if forest is None:
                    if oracle is None:
                        from .relations import D3Oracle

                        oracle = D3Oracle(
                            config["checkpoint"], f"cuda:{gpu}", config["batch_size"]
                        )
                    relation_dir = work / ("relations_" + key[:12])
                    from .relations import infer_forest

                    forest = infer_forest(
                        scene.inference_scene(data),
                        oracle,
                        relation_dir,
                        save_images=False,
                    )
                    cache.put(key, "forest", forest)
                policy = scene.installation_policy(data, forest)
                baseline = cache.get(key, "job", "baseline")
                if baseline is None:
                    baseline = scene.baseline(data, policy)
                    cache.put(key, "job", baseline, "baseline")
                jobs, physical, trajectories = {}, {}, {}

                def simulate(name, job):
                    nonlocal simulator
                    cache.put(key, "job", job, name)
                    p, tr = (
                        cache.get(key, "physics", name),
                        cache.get(key, "trajectory", name),
                    )
                    if p is None or tr is None:
                        if simulator is None:
                            simulator = Simulator(work, gpu, config["isaac_python"])
                        p, tr, _ = simulator.simulate(
                            data, job, cache.get(key, "hulls")
                        )
                        cache.put(key, "physics", p, name)
                        cache.put(key, "trajectory", tr, name)
                    jobs[name], physical[name], trajectories[name] = job, p, tr

                if cache.get(key, "hulls") is None:
                    if simulator is None:
                        simulator = Simulator(work, gpu, config["isaac_python"])
                    _, _, hulls = simulator.simulate(data, baseline, export=True)
                    cache.put(key, "hulls", hulls)
                simulate("baseline", baseline)
                after = cache.get(key, "job", "optimized")
                if after is None:
                    candidate = cache.get(key, "job", "placement")
                    if candidate is None:
                        candidate, details = optimization.place(
                            data, forest, baseline, cache.get(key, "hulls")
                        )
                        cache.put(key, "job", candidate, "placement")
                        cache.put(key, "placement", details)
                    simulate("placement", candidate)
                    for round_id in range(1, 4):
                        best = optimization.choose(physical)
                        if optimization.sufficiently_still(physical[best]):
                            break
                        name = f"settled{round_id}"
                        candidate = cache.get(key, "job", name)
                        if candidate is None:
                            candidate, _ = optimization.settle(
                                data,
                                forest,
                                jobs[best],
                                physical[best],
                                trajectories[best],
                                cache.get(key, "hulls"),
                            )
                        simulate(name, candidate)
                    best = optimization.choose(physical)
                    for repair_id in range(1, 3):
                        best = optimization.choose_repair(physical, best)
                        if optimization.sufficiently_still(physical[best]):
                            break
                        held = [o['index'] for o in physical[best]['objects'] if o['stable']]
                        name = f'repair{repair_id}'
                        candidate = cache.get(key, 'job', name)
                        if candidate is None:
                            candidate, details = optimization.place(
                                data, forest, jobs[best], cache.get(key, 'hulls'),
                                initial_poses=jobs[best]['poses'], hold_indices=held,
                            )
                            cache.put(key, 'placement', details, name)
                        simulate(name, candidate)
                        for round_id in range(1, 4):
                            local = {n: p for n, p in physical.items()
                                     if n == 'baseline' or n.startswith(name)}
                            current = optimization.choose(local)
                            child_name = f'{name}_settled{round_id}'
                            candidate = cache.get(key, 'job', child_name)
                            if candidate is None:
                                candidate, _ = optimization.settle(
                                    data, forest, jobs[current], physical[current],
                                    trajectories[current], cache.get(key, 'hulls'),
                                )
                            simulate(child_name, candidate)
                        local = {n: p for n, p in physical.items()
                                 if n == 'baseline' or n.startswith(name)}
                        current = optimization.choose(local)
                        snapshot_name = f'{name}_snapshot'
                        candidate = cache.get(key, 'job', snapshot_name)
                        if candidate is None:
                            candidate, _ = optimization.settle(
                                data, forest, jobs[current], physical[current],
                                trajectories[current], cache.get(key, 'hulls'),
                                retain_stable=False,
                            )
                        simulate(snapshot_name, candidate)
                        winner = optimization.choose_repair(physical, best)
                        if winner == best:
                            break
                        best = winner
                    best = optimization.choose_repair(physical, best)
                    after = jobs[best]
                    for kind, value in [
                        ("job", after),
                        ("physics", physical[best]),
                        ("trajectory", trajectories[best]),
                    ]:
                        cache.put(key, kind, value, "optimized")
                    cache.put(
                        key,
                        "selection",
                        dict(
                            chosen=best,
                            reused=False,
                            recipe="surface-fitted placement + parent-aware settling + at most 2 repairs retaining stable poses; all bodies dynamic in validation",
                        ),
                    )
                simulate("optimized", after)
                if (
                    jobs["baseline"]["policy"]["mounts"] != after["policy"]["mounts"]
                    or jobs["baseline"]["policy"]["removed"]
                    != after["policy"]["removed"]
                ):
                    raise RuntimeError(
                        "The two arms have different installation/exclusion policies"
                    )
                # Render the final two arms, never intermediate candidate rollouts.
                final_jobs = {n: jobs[n] for n in ["baseline", "optimized"]}
                final_physics = {n: physical[n] for n in final_jobs}
                final_trajectories = {n: trajectories[n] for n in final_jobs}
                cameras, gifs, render_stamp = render_pair(
                    data,
                    final_jobs,
                    final_physics,
                    final_trajectories,
                    destination,
                    work,
                    gpu,
                    config,
                    cache,
                    key,
                )
                score = cache.get(key, "score")
                if score is None:
                    score = exact_score(data, after)
                    cache.put(key, "score", score)
                elif "before_iou_b" in score:
                    score = dict(
                        before=score["before_iou_b"],
                        after=score["after_iou_b"],
                        objects=score["objects"],
                    )
                comparison_source = next(
                    (
                        item.directory / name
                        for name in ["comparisons", "comparison"]
                        if (item.directory / name).is_dir()
                    ),
                    None,
                )
                comparison_destination = (
                    output / "comparisons" / item.group / item.scene_id
                )
                if comparison_source is not None:
                    shutil.copytree(
                        comparison_source, comparison_destination, dirs_exist_ok=True
                    )
                result = dict(
                    status="complete",
                    group=item.group,
                    scene_id=item.scene_id,
                    source=str(item.directory),
                    cache_key=key,
                    render_signature=render_stamp,
                    baseline=metrics(physical["baseline"]),
                    optimized=metrics(physical["optimized"]),
                    coverage=dict(
                        original=data["evaluated_count"],
                        recovered=sum(
                            r.get("auxiliary", False)
                            for i, r in enumerate(data["records"])
                            if i not in policy["removed"]
                        ),
                        fixed_original=sum(
                            i < data["evaluated_count"] for i in policy["mounts"]
                        ),
                        fixed_total=len(policy["mounts"]),
                        excluded=len(policy["removed"]),
                    ),
                    iou_b=score,
                    source_comparisons=str(comparison_destination.relative_to(output))
                    if comparison_source is not None
                    else None,
                    optimization=cache.get(key, "selection"),
                    gifs=gifs,
                    views=cameras,
                    policy=dict(
                        mount_mask_ids=[
                            data["records"][i]["mask_id"] for i in policy["mounts"]
                        ],
                        excluded_mask_ids=[
                            data["records"][i]["mask_id"] for i in policy["removed"]
                        ],
                        wall_labels_available=data["wall_labels_available"],
                    ),
                    objects=[
                        dict(
                            mask_id=r["mask_id"],
                            category=r["category"],
                            auxiliary=r.get("auxiliary", False),
                            parent=forest["nodes"][i]["parent"],
                            pose=after["poses"][i],
                            delta_world=after["matrices"][i],
                            excluded=i in policy["removed"],
                            fixed=i in policy["mounts"],
                        )
                        for i, r in enumerate(data["records"])
                    ],
                )
                write_json(destination / "result.json", result)
                results.append(result)
                print(
                    f"DONE {item.group}/{item.scene_id}: {len(gifs)} GIFs", flush=True
                )
            except Exception:
                result = dict(
                    status="failed",
                    group=item.group,
                    scene_id=item.scene_id,
                    source=str(item.directory),
                    error=traceback.format_exc(),
                )
                write_json(destination / "result.json", result)
                results.append(result)
                print(result["error"], flush=True)
    finally:
        if simulator is not None:
            simulator.close()
        cache.close()
    return results
