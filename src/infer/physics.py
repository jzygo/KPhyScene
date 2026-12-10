"""Adapter to the frozen scene_physics placement/PhysX acceptance recipe."""

import os
import shutil
import time
from pathlib import Path

import numpy as np
import trimesh

from .io import file_identity, read_json, signature, write_json
from .sources import world_mesh


def prepare_geometry(scene_dir, summary):
    from scene_physics.geometry import load_mesh, simplify_collision_mesh

    root = Path(scene_dir) / "artifacts/reconstruction"
    manifest = read_json(root / "render_manifest.json")
    records = []
    meshes = []
    for obj in summary["objects"]:
        full = load_mesh(obj["world_glb"])
        records.append(
            dict(
                obj,
                auxiliary=False,
                source_glb=obj["world_glb"],
                full_bounds=full.bounds.tolist(),
            )
        )
        coarse = simplify_collision_mesh(full)
        meshes.append(
            {"vertices": np.asarray(coarse.vertices), "faces": np.asarray(coarse.faces)}
        )
    return {
        "directory": str(root),
        "scene_id": summary["scene_id"],
        "subset": manifest["subset"],
        "records": records,
        "evaluated_count": len(records),
        "meshes": meshes,
        "frames": manifest["frames"],
    }


def prepare_data(scene_dir):
    root = Path(scene_dir) / "artifacts/reconstruction"
    summary = read_json(root / "summary.json")
    source = read_json(root / "source_scene.json")
    data = prepare_geometry(scene_dir, summary)
    architecture = [trimesh.Trimesh(surface["vertices"], surface["faces"], process=False)
                    for surface in summary.get("architecture", [])]
    if summary.get("reference_geometry"):
        for record in source["objects"]:
            if record.get("is_background") and record.get("model", {}).get("path"):
                vertices, faces = world_mesh(record, source["subset"])
                architecture.append(trimesh.Trimesh(vertices, faces, process=False))
    if not architecture:
        raise ValueError("Missing static scene architecture")
    arch = trimesh.util.concatenate(architecture)
    available = False
    wall_ids = []
    if summary.get("reference_geometry"):
        scene_root = Path(source["_dtt_root"])
        wall_file = scene_root.parent.parent / "objects_relationship/scenes" / summary["scene_id"] / "scene.json"
        if wall_file.is_file():
            wall_ids = [int(o["mask_id"]) for o in read_json(wall_file)["objects"] if o.get("parent_id") == "wall"]
            available = True
        elif source["subset"] == "art":
            native = read_json(source["source"]["scene"])
            walls = {o["id"] for o in native["objects"] if o.get("parent_id") == "wall"}
            wall_ids = [r["mask_id"] for r in source["objects"] if r["object_id"] in walls]
            available = True
    return {
        **data,
        "length": float(
            np.median(
                [np.linalg.norm(np.diff(r["full_bounds"], axis=0)) for r in data["records"]]
            )
        ),
        "architecture": {
            "vertices": np.asarray(arch.vertices),
            "faces": np.asarray(arch.faces),
        },
        "manifest": dict(source, frames=data["frames"]),
        "alignment": np.eye(4).tolist(),
        "wall_ids": wall_ids,
        "wall_labels_available": available,
    }


def run(config, scene_dir, gpu):
    from scene_physics import optimization, rendering, scene
    from scene_physics.cache import Cache
    from scene_physics.pipeline import recipe_signature, render_pair
    from scene_physics.relations import D3Oracle, infer_forest
    from scene_physics.report import metrics
    from scene_physics.simulation import Simulator

    scene_dir = Path(scene_dir)
    root = scene_dir / "artifacts/physics"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["PHYS_WORLD_ENGINE_CACHE"] = str((root / "work/engine_cache").resolve())
    cfg = {
        "output": str(root),
        "checkpoint": config.relations,
        "isaac_python": config.isaac_python,
        "scene_roots": [],
        "batch_size": 2,
        "render_size": config.render_size,
        "max_input_views": config.render_views,
        "reuse_legacy": False,
    }
    key = signature(
        {
            "recipe": recipe_signature(cfg),
            "input": file_identity(scene_dir / "artifacts/reconstruction/summary.json"),
            "render_size": cfg["render_size"],
            "max_input_views": cfg["max_input_views"],
        }
    )
    marker = root / "result.json"
    renderer = signature(Path(rendering.__file__).read_text())
    if marker.exists():
        old = read_json(marker)
        if old.get("key") == key and old.get("renderer") == renderer and all(
            (scene_dir / p).is_file() for p in old["gifs"]
        ):
            return old
    cache = Cache(root / "cache.sqlite3")
    simulator = None
    timings = {}
    try:
        started = time.perf_counter()
        data = cache.get(key, "data")
        if data is None:
            data = prepare_data(scene_dir)
            cache.put(key, "data", data)
        timings["prepare"] = time.perf_counter() - started
        started = time.perf_counter()
        forest = cache.get(key, "forest")
        if forest is None:
            oracle = D3Oracle(config.relations, "cuda:0", 2)
            forest = infer_forest(
                scene.inference_scene(data),
                oracle,
                root / "relations",
                save_images=False,
            )
            cache.put(key, "forest", forest)
            del oracle
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        timings["relations_including_loading"] = time.perf_counter() - started
        policy = scene.installation_policy(data, forest)
        baseline = scene.baseline(data, policy)
        simulator = Simulator(root / "work", gpu, config.isaac_python)
        hulls = cache.get(key, "hulls")
        if hulls is None:
            started = time.perf_counter()
            _, _, hulls = simulator.simulate(data, baseline, export=True)
            cache.put(key, "hulls", hulls)
            timings["hulls_and_simulator_startup"] = time.perf_counter() - started
        jobs = {}
        physical = {}
        trajectories = {}

        def simulate(name, job):
            started = time.perf_counter()
            p = cache.get(key, "physics", name)
            tr = cache.get(key, "trajectory", name)
            if p is None or tr is None:
                p, tr, _ = simulator.simulate(data, job, hulls)
                cache.put(key, "physics", p, name)
                cache.put(key, "trajectory", tr, name)
            jobs[name] = job
            physical[name] = p
            trajectories[name] = tr
            cache.put(key, "job", job, name)
            timings[f"simulate_{name}"] = time.perf_counter() - started

        print(f"PHYSICS {data['scene_id']}: simulate baseline", flush=True)
        simulate("baseline", baseline)
        after = cache.get(key, "job", "optimized")
        chosen = cache.get(key, "selection")
        if after is None:
            placement = cache.get(key, "job", "placement")
            if placement is None:
                started = time.perf_counter()
                placement, details = optimization.place(data, forest, baseline, hulls)
                cache.put(key, "placement", details)
                timings["placement"] = time.perf_counter() - started
            simulate("placement", placement)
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
                        hulls,
                    )
                simulate(name, candidate)
            chosen = optimization.choose(physical)
            after = jobs[chosen]
            cache.put(key, "selection", chosen)
        # The selected candidate has already passed the exact same simulation.
        # Preserve its measured trajectory instead of launching PhysX again.
        selected_physics = physical.get(chosen)
        selected_trajectory = trajectories.get(chosen)
        if selected_physics is None:
            selected_physics = cache.get(key, "physics", chosen)
            selected_trajectory = cache.get(key, "trajectory", chosen)
        if selected_physics is not None and selected_trajectory is not None:
            cache.put(key, "physics", selected_physics, "optimized")
            cache.put(key, "trajectory", selected_trajectory, "optimized")
        simulate("optimized", after)
        from .lifecycle import record_physics

        started = time.perf_counter()
        record_physics(scene_dir, data, jobs, physical, trajectories)
        timings["record_states"] = time.perf_counter() - started
        simulator.close()
        simulator = None
        final = {n: jobs[n] for n in ("baseline", "optimized")}
        started = time.perf_counter()
        print(f"PHYSICS {data['scene_id']}: render baseline and {chosen}", flush=True)
        cameras, files, stamp = render_pair(
            data,
            final,
            {n: physical[n] for n in final},
            {n: trajectories[n] for n in final},
            root,
            root / "work",
            gpu,
            cfg,
            cache,
            key,
        )
        timings["rest_render"] = time.perf_counter() - started
        gifs = []
        for name in files:
            dest = scene_dir / (Path(name).stem + "_rest.gif")
            shutil.copy2(root / name, dest)
            gifs.append(dest.name)
        for name in final:
            (root / f"{name}_trajectory.npz").write_bytes(trajectories[name])
            write_json(root / f"{name}_job.json", jobs[name])
        result = {
            "status": "complete",
            "key": key,
            "views": cameras,
            "gifs": gifs,
            "render_signature": stamp,
            "renderer": renderer,
            "chosen": chosen,
            "baseline": metrics(physical["baseline"]),
            "optimized": metrics(physical["optimized"]),
            "policy": policy,
            "objects": [
                {
                    "mask_id": r["mask_id"],
                    "delta_world": after["matrices"][i],
                    "excluded": i in policy["removed"],
                    "fixed": i in policy["mounts"],
                }
                for i, r in enumerate(data["records"])
            ],
            "recipe": "scene_physics place + at most 3 bounded settle rounds; frozen acceptance",
            "wall_breakdown_seconds": timings,
        }
        write_json(marker, result)
        return result
    finally:
        if simulator is not None:
            simulator.close()
        cache.close()
