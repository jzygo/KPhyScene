"""Re-evaluate saved poses with original floor collisions only, without optimizing."""

import sqlite3  # Before model-environment numerical libraries.
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import trimesh

from . import scene
from .filtered_batch import aggregate, arrays, load_pair, reference_mesh, scored_metrics
from .geometry import load_mesh, read_json, write_json
from .simulation import Simulator


EVALUATION_VERSION = "original-floor-only-fixed-poses-v1"


def floor_collision(data, source_root):
    """Keep exact original floor assets, including thickness and footprint."""
    backgrounds = [r for r in data["manifest"]["objects"]
                   if r.get("is_background") and r.get("model")]
    floors = [r for r in backgrounds if str(r.get("category", "")).lower() in {"floor", "ground"}]
    if not floors:
        raise ValueError(f"No explicitly labelled original floor: {data['scene_id']}")
    mesh = trimesh.util.concatenate([reference_mesh(r, source_root) for r in floors])
    return arrays(mesh), dict(
        mode="original_floor_only",
        source="Exact original floor assets; original floor geometry, thickness and footprint preserved",
        floor_mask_ids=[int(r["mask_id"]) for r in floors],
        ignored_background_mask_ids=[int(r["mask_id"]) for r in backgrounds if r not in floors],
        floor_bounds=mesh.bounds.tolist(), floor_faces=len(mesh.faces),
        foreground_collisions="unchanged",
    )


def remeasure(old, data, gt_data, gt_bounds, simulator, collision_policy):
    policy = deepcopy(old["generated_policy"])
    before_job = scene.baseline(data, policy)
    after_job = dict(poses=[o["pose"] for o in old["objects"]],
                     matrices=[o["delta_world"] for o in old["objects"]], policy=policy)
    if [int(r["mask_id"]) for r in data["records"]] != [int(o["mask_id"]) for o in old["objects"]]:
        raise ValueError("Saved poses and retained source object order differ")
    original, _, _ = simulator.simulate(
        gt_data, scene.baseline(gt_data, dict(mounts=[], removed=[], wall_ids=[])))
    eligible = {int(o["mask_id"]) for o in original["objects"] if o["stable"]}
    # Same collision decomposition/reuse sequence as the original evaluation.
    _, _, hulls = simulator.simulate(data, before_job, export=True)
    before, _, _ = simulator.simulate(data, before_job, hulls)
    after, _, _ = simulator.simulate(data, after_job, hulls)
    by_arm = {name: {int(o["mask_id"]): o for o in p["objects"]}
              for name, p in [("original", original), ("baseline", before), ("optimized", after)]}
    result = deepcopy(old)
    ious = []
    from pipeline.evaluation.metrics import box_metrics
    for i, row in enumerate(result["objects"]):
        mid = int(row["mask_id"])
        row.update(eligible=mid in eligible,
                   exclusion_reason=None if mid in eligible else "unstable_in_filtered_original")
        for arm in by_arm:
            row[arm] = by_arm[arm][mid]
        row.pop("iou_b", None)
        if mid in eligible:
            bounds = np.asarray(gt_bounds[i])
            b = box_metrics(np.asarray(data["records"][i]["full_bounds"]), bounds)["iou_b"]
            a = box_metrics(load_mesh(row["source_glb"], np.asarray(row["delta_world"])).bounds, bounds)["iou_b"]
            row["iou_b"] = dict(before=b, after=a)
            if b is not None and a is not None:
                ious.append((b, a))
    result.update(
        evaluation_version=EVALUATION_VERSION,
        collision_policy=collision_policy,
        optimization_rerun=False,
        optimization_selection_protocol="unchanged: saved optimization used full static architecture",
        eligible_mask_ids=sorted(eligible),
        excluded_original_unstable_mask_ids=sorted(set(by_arm["original"]) - eligible),
        original=scored_metrics(original, set(by_arm["original"])),
        baseline=scored_metrics(before, eligible), optimized=scored_metrics(after, eligible),
        previous_eligible_mask_ids=old["eligible_mask_ids"],
        previous_mask_metrics={arm: scored_metrics(p, set(old["eligible_mask_ids"]))
                               for arm, p in [("baseline", before), ("optimized", after)]},
        iou_b=dict(before=float(np.mean([x[0] for x in ious])),
                   after=float(np.mean([x[1] for x in ious])), objects=len(ious)) if ious else None,
        protocol=dict(before["protocol"], static_architecture_collision="original floor only; walls, doors, windows, ceiling and all other background colliders excluded"),
    )
    return result


def run_partition(items, gpu, config):
    output = Path(config["output"])
    work = Path(config["scratch"]) / f"gpu_{gpu}"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["PHYS_WORLD_ENGINE_CACHE"] = str(work / "engine_cache")
    simulator = None
    count = 0
    try:
        for row in items:
            pending = output / ".floor_only_pending" / row["group"] / row["scene_id"] / "result.json"
            if pending.is_file():
                previous = read_json(pending)
                if previous.get("evaluation_version") == EVALUATION_VERSION:
                    count += 1
                    continue
            started = time.monotonic()
            old = read_json(output / row["group"] / row["scene_id"] / "result.json")
            if old.get("evaluation_version") == EVALUATION_VERSION:
                write_json(pending, old)
                count += 1
                continue
            print(f"START GPU={gpu} {row['scene_id']}", flush=True)
            data, gt_data, gt_bounds, root = load_pair(Path(old["source"]), old.get("collision_cleanup", False))
            floor, policy = floor_collision(data, root)
            data["collision_architecture"] = floor
            gt_data["collision_architecture"] = floor
            if simulator is None:
                simulator = Simulator(work, gpu, config["isaac_python"])
            result = remeasure(old, data, gt_data, gt_bounds, simulator, policy)
            result["reevaluation_seconds"] = time.monotonic() - started
            write_json(pending, result)
            count += 1
            print(f"DONE GPU={gpu} {row['scene_id']} eligible={len(result['eligible_mask_ids'])} "
                  f"stable={result['baseline']['stable_objects']}->{result['optimized']['stable_objects']} "
                  f"seconds={result['reevaluation_seconds']:.1f}", flush=True)
            shutil.rmtree(work / "simulation", ignore_errors=True)
    finally:
        if simulator is not None:
            simulator.close()
        if count == len(items):
            shutil.rmtree(work, ignore_errors=True)
    return count


def snapshot(output, manifest):
    path = output / "evaluation_with_architecture.json"
    if path.is_file():
        return
    scenes = []
    for item in manifest["scenes"]:
        r = read_json(output / item["group"] / item["scene_id"] / "result.json")
        scenes.append({k: r[k] for k in ["group", "scene_id", "eligible_mask_ids",
            "excluded_original_unstable_mask_ids", "original", "baseline", "optimized", "iou_b", "protocol"]} | dict(
            objects=[{k: o[k] for k in ["mask_id", "category", "eligible", "original", "baseline", "optimized"]}
                     for o in r["objects"]]))
    write_json(path, dict(collision_policy="full static architecture", metrics=read_json(output / "metrics.json"), scenes=scenes))


def commit(output, manifest):
    for item in manifest["scenes"]:
        pending = output / ".floor_only_pending" / item["group"] / item["scene_id"] / "result.json"
        result = read_json(pending)
        assert result["evaluation_version"] == EVALUATION_VERSION
        old = read_json(output / item["group"] / item["scene_id"] / "result.json")
        assert [o["pose"] for o in result["objects"]] == [o["pose"] for o in old["objects"]]
        assert [o["delta_world"] for o in result["objects"]] == [o["delta_world"] for o in old["objects"]]
        assert result["relations"] == old["relations"]
        assert result["optimization"] == old["optimization"]
    for item in manifest["scenes"]:
        relative = Path(item["group"]) / item["scene_id"] / "result.json"
        (output / ".floor_only_pending" / relative).replace(output / relative)
    aggregate(output, manifest)
    shutil.rmtree(output / ".floor_only_pending")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm/phys_opt_floor_only_20261116"))
    args = parser.parse_args()
    output = args.output.absolute()
    manifest = read_json(output / "selection.json")
    snapshot(output, manifest)
    # Balance existing scenes by object count; physics/pose rules are unchanged.
    partitions = [[] for _ in args.gpus]
    loads = [0] * len(partitions)
    for row in sorted(manifest["scenes"], key=lambda r: -read_json(output / r["group"] / r["scene_id"] / "result.json")["retained_count"]):
        i = min(range(len(loads)), key=loads.__getitem__)
        partitions[i].append(row)
        loads[i] += read_json(output / row["group"] / row["scene_id"] / "result.json")["retained_count"]
    config = dict(output=str(output), scratch=str(args.scratch), isaac_python="/data/jizy/tools/isaac_sim/python.sh")
    with ProcessPoolExecutor(max_workers=len(args.gpus), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_partition, part, gpu, config)
                   for part, gpu in zip(partitions, args.gpus) if part]
        for future in as_completed(futures):
            print("PARTITION DONE", future.result(), flush=True)
    commit(output, manifest)
    config = read_json(output / "run_config.json")
    config["reevaluation"] = dict(version=EVALUATION_VERSION, mode="original_floor_only", optimization_rerun=False,
                                  source_poses="unchanged previous optimization results", complete_scenes=len(manifest["scenes"]),
                                  code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in [Path(__file__), Path(__file__).with_name("simulation.py")]})
    write_json(output / "run_config.json", config)
    print(f"COMPLETE={len(manifest['scenes'])} floor-only re-evaluations; poses and GLBs unchanged", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
