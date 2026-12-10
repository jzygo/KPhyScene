"""Remove reference-unstable objects before all generated physics and optimization."""

import sqlite3  # Before numerical libraries from the model environment.
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gc
import hashlib
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
import trimesh

from . import scene
from .filtered_batch import aggregate, load_pair, optimize, scored_metrics
from .geometry import load_mesh, read_json, write_json
from .reevaluate import EVALUATION_VERSION as REFERENCE_VERSION, floor_collision
from .simulation import Simulator


VERSION = "reference-upfront-removal-floor-only-v1"


def apply_floor_collision(data, gt_data, floor):
    # Preserve the established ground-plane extraction context. A floor slab
    # alone has a lower-half underside which architecture_planes would mistake
    # for the room floor. Only collider input changes; placement stays on the
    # original room's detected floor plane.
    return dict(data, collision_architecture=floor), dict(gt_data, collision_architecture=floor)


def subset(data, keep):
    keep = set(map(int, keep))
    indices = [i for i, r in enumerate(data["records"]) if int(r["mask_id"]) in keep]
    result = dict(data, records=[data["records"][i] for i in indices],
                  meshes=[data["meshes"][i] for i in indices], evaluated_count=len(indices))
    if indices:
        result["length"] = float(np.median([
            np.linalg.norm(np.diff(r["full_bounds"], axis=0)) for r in result["records"]]))
    # Foreground metadata also follows the active set; floor metadata is retained.
    result["manifest"] = dict(data["manifest"], objects=[
        r for r in data["manifest"]["objects"]
        if r.get("is_background") or int(r["mask_id"]) in keep])
    return result


def restrict_forest(forest, records):
    """Remap surviving indices and remove every edge/candidate to a removed body."""
    mids = [int(r["mask_id"]) for r in records]
    new_index = {mid: i for i, mid in enumerate(mids)}
    by_mid = {int(n["mask_id"]): n for n in forest["nodes"]}
    old_mid = {int(n["index"]): int(n["mask_id"]) for n in forest["nodes"]}
    nodes, broken = [], []
    for i, mid in enumerate(mids):
        node = deepcopy(by_mid[mid])
        node["index"] = i
        parent = node["parent"]
        if isinstance(parent, int):
            parent_mid = old_mid[parent]
            if parent_mid in new_index:
                node["parent"] = new_index[parent_mid]
            else:
                broken.append(dict(mask_id=mid, removed_parent_mask_id=parent_mid))
                node.update(parent="unresolved", relation="unresolved", confidence=0.0,
                            status="parent_removed_by_reference_filter")
                node.pop("pair_prediction", None)
        if "candidate_order" in node:
            node["candidate_order"] = [dict(c, index=new_index[old_mid[c["index"]]])
                                       for c in node["candidate_order"] if old_mid[c["index"]] in new_index]
        nodes.append(node)
    return dict(nodes=nodes, oracle=forest.get("oracle"),
                pruning=dict(removed_parent_edges=broken, inference_rerun=False,
                             rule="Surviving cached D3 relations only; removed parents become unresolved; no removed candidates"))


def reference_filter(old, data, gt_data, simulator):
    """A fixed point computed exclusively from GT, before any generated rollout."""
    initial_ids = {int(o["mask_id"]) for o in old["objects"]}
    initial_keep = {int(o["mask_id"]) for o in old["objects"] if o["original"]["stable"]}
    assert initial_keep == set(old["eligible_mask_ids"])
    history = [dict(stage="cached_original_after_generation_retention_filter",
                    evaluation_version=old["evaluation_version"], length=old["length"],
                    tested_mask_ids=sorted(initial_ids), removed_mask_ids=sorted(initial_ids-initial_keep),
                    stable_mask_ids=sorted(initial_keep))]
    current = set(initial_keep)
    last = None
    for iteration in range(len(initial_keep) + 1):
        if not current:
            return subset(data, []), subset(gt_data, []), None, history
        active_data, active_gt = subset(data, current), subset(gt_data, current)
        # Both sides use the same active-only scale and exact original floor.
        assert active_data["length"] == active_gt["length"]
        job = scene.baseline(active_gt, dict(mounts=[], removed=[], wall_ids=[]))
        last, _, _ = simulator.simulate(active_gt, job)
        stable = {int(o["mask_id"]) for o in last["objects"] if o["stable"]}
        rejected = [dict(mask_id=int(o["mask_id"]), max_drift_over_length=o["max_drift_over_length"],
                         max_rotation_deg=o["max_rotation_deg"], fallen=o["fallen"])
                    for o in last["objects"] if not o["stable"]]
        history.append(dict(stage="revalidate_after_removal", iteration=iteration+1,
                            length=active_gt["length"], tested_mask_ids=sorted(current),
                            removed_mask_ids=sorted(current-stable), stable_mask_ids=sorted(stable),
                            rejected=rejected))
        if stable == current:
            return active_data, active_gt, last, history
        current = stable
    raise RuntimeError("Monotone reference filtering did not converge")


def export_subset(directory, destination, records, matrices):
    """The final GLB contains only active objects, preserving source appearance."""
    if not records:
        return
    visual = trimesh.load(Path(directory) / "predicted_scene.glb", force="scene", process=False)
    result = trimesh.Scene(base_frame=visual.graph.base_frame)
    lookup = {int(r["mask_id"]): np.asarray(m) for r, m in zip(records, matrices)}
    seen = set()
    for node in visual.graph.nodes_geometry:
        match = re.match(r"object_(\d+)_", node)
        if match is None:
            raise ValueError(f"Unmapped source GLB node: {node}")
        mid = int(match[1])
        if mid not in lookup:
            continue
        transform, geometry = visual.graph[node]
        result.add_geometry(visual.geometry[geometry], node_name=node, geom_name=geometry,
                            transform=lookup[mid] @ transform)
        seen.add(mid)
    if seen != set(lookup):
        raise ValueError("Export is missing active objects")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    temp.write_bytes(result.export(file_type="glb"))
    temp.replace(destination)


def empty_physics():
    return dict(objects=[], evaluated_objects=[], metrics=dict(initial_max_penetration_over_length=0.0), protocol={})


def run_partition(items, gpu, config):
    output = Path(config["output"])
    work = Path(config["scratch"]) / f"gpu_{gpu}"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["PHYS_WORLD_ENGINE_CACHE"] = str(work / "engine_cache")
    simulator = None
    completed = 0
    try:
        for item in items:
            dest = output / ".upfront_pending" / item["group"] / item["scene_id"]
            path = dest / "result.json"
            if path.is_file():
                previous = read_json(path)
                if previous.get("evaluation_version") == VERSION and (
                    not previous["active_count"] or (dest / "optimized_scene.glb").is_file()
                ):
                    completed += 1
                    continue
            old = read_json(output / item["group"] / item["scene_id"] / "result.json")
            if old.get("evaluation_version") != REFERENCE_VERSION:
                raise ValueError("Upfront removal requires the audited original-floor-only reference results")
            started = time.monotonic()
            print(f"START GPU={gpu} {item['scene_id']}", flush=True)
            initial_ids = {int(o["mask_id"]) for o in old["objects"]}
            keep = {int(o["mask_id"]) for o in old["objects"] if o["original"]["stable"]}
            if keep:
                data, gt_data, bounds, root = load_pair(Path(old["source"]), old.get("collision_cleanup", False), keep)
                gt_bounds = {int(r["mask_id"]): b for r, b in zip(data["records"], bounds)}
                floor, collision_policy = floor_collision(data, root)
                data, gt_data = apply_floor_collision(data, gt_data, floor)
                if simulator is None:
                    simulator = Simulator(work, gpu, config["isaac_python"])
                data, gt_data, reference, history = reference_filter(old, data, gt_data, simulator)
                active = {int(r["mask_id"]) for r in data["records"]}
            else:
                data = None
                active = set()
                collision_policy = deepcopy(old["collision_policy"])
                gt_bounds = {}
                reference = None
                history = [dict(stage="cached_original_after_generation_retention_filter",
                                evaluation_version=old["evaluation_version"], length=old["length"],
                                tested_mask_ids=sorted(initial_ids), removed_mask_ids=sorted(initial_ids),
                                stable_mask_ids=[])]
            exclusion = dict(source="GT stability only; no generated physics used for inclusion",
                             fixed_before_optimization=True, initial_retained_mask_ids=sorted(initial_ids),
                             active_mask_ids=sorted(active), excluded_mask_ids=sorted(initial_ids-active),
                             passes=history, removed_from_collision=True, removed_from_optimization=True,
                             removed_from_evaluation=True, removed_from_export=True)
            write_json(dest / "exclusion.json", exclusion)
            if active:
                assert all(o["stable"] for o in reference["objects"])
                forest = restrict_forest(old["relations"], data["records"])
                def progress(name, physics):
                    ids = {int(o["mask_id"]) for o in physics["objects"]}
                    if ids != active:
                        raise RuntimeError("Removed body entered a generated rollout")
                    print(f"STEP GPU={gpu} {item['scene_id']} {name} "
                          f"stable={sum(o['stable'] for o in physics['objects'])}/{len(active)}", flush=True)
                # Restart from the original generation, not previous optimized poses.
                job, before, after, selection = optimize(data, forest, simulator, progress)
                selection["reference_exclusions_applied_before_optimization"] = True
                export_subset(old["source"], dest / "optimized_scene.glb", data["records"], job["matrices"])
                by_before = {int(o["mask_id"]): o for o in before["objects"]}
                by_after = {int(o["mask_id"]): o for o in after["objects"]}
                by_gt = {int(o["mask_id"]): o for o in reference["objects"]}
                objects, ious = [], []
                from pipeline.evaluation.metrics import box_metrics
                for i, record in enumerate(data["records"]):
                    mid = int(record["mask_id"])
                    target = np.asarray(gt_bounds[mid])
                    b = box_metrics(np.asarray(record["full_bounds"]), target)["iou_b"]
                    a = box_metrics(load_mesh(record["source_glb"], np.asarray(job["matrices"][i])).bounds, target)["iou_b"]
                    objects.append(dict(mask_id=mid, object_id=record["object_id"], category=record["category"],
                                        source_glb=record["source_glb"], eligible=True, exclusion_reason=None,
                                        original=by_gt[mid], baseline=by_before[mid], optimized=by_after[mid],
                                        pose=job["poses"][i], delta_world=job["matrices"][i],
                                        parent=forest["nodes"][i]["parent"], iou_b=dict(before=b, after=a)))
                    if b is not None and a is not None:
                        ious.append((b, a))
                metrics = dict(original=scored_metrics(reference, active), baseline=scored_metrics(before, active),
                               optimized=scored_metrics(after, active))
                protocol = dict(before["protocol"], static_architecture_collision="original floor only")
                length = data["length"]
            else:
                objects, ious = [], []
                metrics = {arm: scored_metrics(empty_physics(), set()) for arm in ["original", "baseline", "optimized"]}
                job = dict(policy=dict(mounts=[], removed=[], wall_ids=[]))
                forest = dict(nodes=[], oracle=old["relations"].get("oracle"))
                selection = dict(chosen="no_eligible_objects", candidates={})
                protocol = dict(old["protocol"], static_architecture_collision="original floor only")
                length = None
            result = dict(version=VERSION, evaluation_version=VERSION, status="complete", group=old["group"],
                          scene_id=old["scene_id"], source=old["source"], source_root=old["source_root"],
                          gpu=gpu, length=length, initial_length=old["length"],
                          retained_count=len(initial_ids), active_count=len(active),
                          eligible_mask_ids=sorted(active), excluded_original_unstable_mask_ids=sorted(initial_ids-active),
                          reference_filter=exclusion, excluded_objects_participate=False,
                          collision_policy=collision_policy, optimization_rerun=True,
                          reference_policy="GT-only upfront exclusion, recursively revalidated before optimization; excluded bodies absent from all generated physics, candidate objectives, scoring and GLB export",
                          generated_policy=job["policy"], optimization=selection, relations=forest,
                          protocol=protocol, collision_cleanup=old.get("collision_cleanup", False),
                          objects=objects, **metrics,
                          iou_b=dict(before=float(np.mean([x[0] for x in ious])), after=float(np.mean([x[1] for x in ious])), objects=len(ious)) if ious else None,
                          optimized_scene="optimized_scene.glb" if active else None,
                          elapsed_seconds=time.monotonic()-started)
            write_json(path, result)
            completed += 1
            print(f"DONE GPU={gpu} {item['scene_id']} active={len(active)}/{len(initial_ids)} "
                  f"stable={result['baseline']['stable_objects']}->{result['optimized']['stable_objects']} "
                  f"seconds={result['elapsed_seconds']:.1f}", flush=True)
            shutil.rmtree(work / "simulation", ignore_errors=True)
            gc.collect()
    finally:
        if simulator is not None:
            simulator.close()
        if completed == len(items):
            shutil.rmtree(work, ignore_errors=True)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm/phys_opt_upfront_20261116"))
    args = parser.parse_args()
    output = args.output.absolute()
    manifest = read_json(output / "selection.json")
    snapshot = output / "evaluation_before_upfront_exclusion.json"
    if not snapshot.is_file():
        write_json(snapshot, dict(metrics=read_json(output / "metrics.json"), scenes=[
            read_json(output / row["group"] / row["scene_id"] / "result.json") for row in manifest["scenes"]]))
    prior = read_json(snapshot)
    initial = dict(version=VERSION, basis="GT stable mask from audited original-floor-only simulations; no generated stability condition",
                   scenes=[dict(group=r["group"], scene_id=r["scene_id"], initial_retained_count=r["retained_count"],
                                initially_stable_gt_mask_ids=r["eligible_mask_ids"],
                                initially_excluded_gt_mask_ids=r["excluded_original_unstable_mask_ids"])
                           for r in prior["scenes"]])
    write_json(output / "exclusion_manifest.json", initial)
    weights = {(r["group"], r["scene_id"]): max(1, len(r["eligible_mask_ids"])) for r in prior["scenes"]}
    partitions = [[] for _ in args.gpus]
    loads = [0] * len(partitions)
    for row in sorted(manifest["scenes"], key=lambda r: -weights[r["group"],r["scene_id"]]):
        i = min(range(len(loads)), key=loads.__getitem__)
        partitions[i].append(row)
        loads[i] += weights[row["group"], row["scene_id"]]
    config = dict(output=str(output), scratch=str(args.scratch), isaac_python="/data/jizy/tools/isaac_sim/python.sh")
    with ProcessPoolExecutor(max_workers=len(args.gpus), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_partition, part, gpu, config) for part, gpu in zip(partitions,args.gpus) if part]
        for future in as_completed(futures):
            print("PARTITION DONE",future.result(),flush=True)
    records = []
    for row in manifest["scenes"]:
        dest = output / ".upfront_pending" / row["group"] / row["scene_id"]
        r = read_json(dest / "result.json")
        assert r["evaluation_version"] == VERSION and r["excluded_objects_participate"] is False
        assert {o["mask_id"] for o in r["objects"]} == set(r["eligible_mask_ids"])
        records.append(r["reference_filter"] | dict(group=row["group"],scene_id=row["scene_id"]))
    for row in manifest["scenes"]:
        relative = Path(row["group"]) / row["scene_id"]
        pending, dest = output / ".upfront_pending" / relative, output / relative
        r = read_json(pending / "result.json")
        if r["active_count"]:
            (pending / "optimized_scene.glb").replace(dest / "optimized_scene.glb")
        else:
            (dest / "optimized_scene.glb").unlink(missing_ok=True)
        (pending / "result.json").replace(dest / "result.json")
    write_json(output / "exclusion_manifest.json",dict(version=VERSION, fixed_before_optimization=True, scenes=records))
    shutil.rmtree(output / ".upfront_pending")
    aggregate(output,manifest)
    cfg=read_json(output / "run_config.json")
    cfg["upfront_exclusion_reoptimization"]=dict(version=VERSION, scenes=len(records),
        optimization_rerun=True,excluded_bodies_participate=False, floor_collision="exact original floor only",
        reference_filter="cached GT gate, followed by iterative GT-only removal validation; frozen before optimization",
        length="median generated AABB diagonal of active objects only, recomputed during GT filter, fixed during optimization",
        relations="reuse and remap surviving D3 relations; removed parent becomes unresolved; no new generation",
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    write_json(output / "run_config.json",cfg)
    print(f"COMPLETE={len(records)} upfront-filtered reoptimizations",flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
