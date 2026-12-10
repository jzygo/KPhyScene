"""Optimize retained predictions; score only objects stable in filtered originals.

No generation is performed. Final artifacts are JSON and one transformed GLB;
collision geometry, cooking caches and trajectories live in disposable scratch.
"""

import sqlite3  # Before NumPy / the model environment's C++ runtime.
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
import trimesh

from . import optimization, scene
from .geometry import (DEFAULT_CHECKPOINT, WORLD_FROM_GLB, load_mesh, read_json,
                       simplify_collision_mesh, write_json)
from .simulation import Simulator


VERSION = "retained-original-stability-v1"


def source(directory, summary):
    index = read_json(directory / "input_scene_index.json")
    root = next(Path(r["path"]) for r in index["scenes"]
                if r["scene_id"] == directory.name)
    if (root / "scene_result.json").is_file():
        return root, read_json(root / "scene_result.json")
    from multi_view_trellisv2_common.art import read_art_scene
    return root, read_art_scene(root, load_meshes=False, load_materials=False)


def reference_mesh(record, root):
    if record.get("model", {}).get("source_format") == "art_npz":
        from multi_view_trellisv2_common.art import load_object_mesh
        v, f, _ = load_object_mesh(record)
        mesh = trimesh.Trimesh(v, f, process=False)
        mesh.apply_transform(np.asarray(record["world_from_model"]))
        return mesh
    path = Path(record["model"]["path"])
    if not path.is_absolute():
        path = root / path
    return load_mesh(path, WORLD_FROM_GLB @ np.asarray(record.get("world_from_model", np.eye(4))))


def arrays(mesh):
    return dict(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces))


def clean_collision(mesh):
    """Repair malformed collision soups only; never alter the exported asset."""
    import open3d as o3d
    fixed = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh["vertices"]),
        o3d.utility.Vector3iVector(mesh["faces"]))
    fixed.remove_duplicated_vertices()
    fixed.remove_duplicated_triangles()
    fixed.remove_degenerate_triangles()
    fixed.remove_non_manifold_edges()
    fixed.remove_unreferenced_vertices()
    fixed.orient_triangles()
    if len(fixed.triangles) > 5000:
        fixed = fixed.simplify_quadric_decimation(5000)
    result = dict(vertices=np.asarray(fixed.vertices), faces=np.asarray(fixed.triangles))
    if not len(result["faces"]):
        raise ValueError("Collision cleaning removed all triangles")
    return result


def load_pair(directory, clean_collisions=False, retained_mask_ids=None):
    directory = Path(directory)
    summary = read_json(directory / "summary.json")
    root, manifest = source(directory, summary)
    observations = read_json(directory / "render_manifest.json")
    records = [dict(r, auxiliary=False) for r in summary["objects"]]
    retained = [int(r["mask_id"]) for r in records]
    declared = read_json(directory / "output_filter.json")["retained_mask_ids"]
    if set(retained) != set(map(int, declared)) or len(set(retained)) != len(retained):
        raise ValueError("Retained object lists disagree or contain duplicate IDs")
    if retained_mask_ids is not None:
        wanted = set(map(int, retained_mask_ids))
        if not wanted or not wanted.issubset(retained):
            raise ValueError("Requested foreground subset is empty or contains unknown IDs")
        records = [r for r in records if int(r["mask_id"]) in wanted]
    alignment = read_json(directory / "alignment.json")
    if alignment.get("status") not in ("complete", "disabled"):
        raise ValueError("Source alignment is incomplete")
    meta = {int(r["mask_id"]): r for r in manifest["objects"]}
    generated, original, original_bounds = [], [], []
    for row in records:
        path = scene.object_path(directory, row)
        mesh = load_mesh(path)
        row.update(source_glb=str(path), full_bounds=mesh.bounds.tolist())
        generated.append(arrays(simplify_collision_mesh(mesh)))
        gt = reference_mesh(meta[int(row["mask_id"])], root)
        original_bounds.append(gt.bounds.tolist())
        original.append(arrays(simplify_collision_mesh(gt)))
    background = [reference_mesh(r, root) for r in manifest["objects"]
                  if r.get("is_background") and r.get("model")]
    if not background:
        raise ValueError("No source static architecture")
    architecture = arrays(trimesh.util.concatenate(background))
    length = float(np.median([np.linalg.norm(np.diff(r["full_bounds"], axis=0)) for r in records]))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Invalid shared scene length")
    data = dict(directory=str(directory), scene_id=directory.name,
                subset=summary["subset"], records=records,
                evaluated_count=len(records), meshes=generated, length=length,
                architecture=architecture, frames=observations["frames"],
                manifest=dict(manifest, frames=observations["frames"]),
                alignment=alignment.get("predicted_world_to_gt_world", np.eye(4).tolist()),
                wall_ids=[], wall_labels_available=False)
    gt_data = dict(data, meshes=original)
    if clean_collisions:
        data["meshes"] = [clean_collision(m) for m in generated]
        gt_data["meshes"] = [clean_collision(m) for m in original]
    return data, gt_data, original_bounds, root


def scored_metrics(physics, eligible):
    objects = [o for o in physics["objects"] if int(o["mask_id"]) in eligible]
    def mean(key):
        return float(np.mean([o[key] for o in objects])) if objects else None
    return dict(objects=len(objects), stable_objects=sum(o["stable"] for o in objects),
                fallen_objects=sum(o["fallen"] for o in objects),
                stable_fraction=mean("stable"), fallen_fraction=mean("fallen"),
                mean_max_drift_over_length=mean("max_drift_over_length"),
                mean_max_rotation_deg=mean("max_rotation_deg"),
                perturb_mean_max_drift_over_length=mean("perturb_max_drift_over_length"),
                settled_last_second_fraction=mean("settled_last_second"),
                fixed_objects=sum(o["anchored"] for o in objects),
                all_eligible_stable=all(o["stable"] for o in objects) if objects else None,
                scene_initial_max_penetration_over_length=physics["metrics"]["initial_max_penetration_over_length"])


def optimize(data, forest, simulator, callback):
    # Reference eligibility is deliberately unavailable to this function.
    mounts = [i for i, node in enumerate(forest["nodes"])
              if node["parent"] in ("wall", "ceiling") and node["status"] == "accepted"]
    policy = dict(mounts=mounts, removed=[], wall_ids=[],
                  policy="Retained objects only; accepted D3 wall/ceiling mounts kinematic; no GT-based removals")
    baseline = scene.baseline(data, policy)
    _, _, hulls = simulator.simulate(data, baseline, export=True)
    jobs, physics, trajectories = {}, {}, {}
    def simulate(name, job):
        p, tr, _ = simulator.simulate(data, job, hulls)
        jobs[name], physics[name], trajectories[name] = job, p, tr
        callback(name, p)
    simulate("baseline", baseline)
    candidate, _ = optimization.place(data, forest, baseline, hulls)
    simulate("placement", candidate)
    for round_id in range(1, 4):
        best = optimization.choose(physics)
        if optimization.sufficiently_still(physics[best]):
            break
        candidate, _ = optimization.settle(data, forest, jobs[best], physics[best], trajectories[best], hulls)
        simulate(f"settled{round_id}", candidate)
    best = optimization.choose(physics)
    for repair_id in range(1, 3):
        best = optimization.choose_repair(physics, best)
        if optimization.sufficiently_still(physics[best]):
            break
        name = f"repair{repair_id}"
        held = [o["index"] for o in physics[best]["objects"] if o["stable"]]
        candidate, _ = optimization.place(data, forest, jobs[best], hulls,
                                          initial_poses=jobs[best]["poses"], hold_indices=held)
        simulate(name, candidate)
        for round_id in range(1, 4):
            local = {n: p for n, p in physics.items() if n == "baseline" or n.startswith(name)}
            current = optimization.choose(local)
            if optimization.sufficiently_still(physics[current]):
                break
            candidate, _ = optimization.settle(data, forest, jobs[current], physics[current], trajectories[current], hulls)
            simulate(f"{name}_settled{round_id}", candidate)
        local = {n: p for n, p in physics.items() if n == "baseline" or n.startswith(name)}
        current = optimization.choose(local)
        candidate, _ = optimization.settle(data, forest, jobs[current], physics[current], trajectories[current], hulls,
                                            retain_stable=False)
        simulate(f"{name}_snapshot", candidate)
        winner = optimization.choose_repair(physics, best)
        if winner == best:
            break
        best = winner
    best = optimization.choose_repair(physics, best)
    return jobs[best], physics["baseline"], physics[best], dict(
        chosen=best, candidates={n: scored_metrics(p, {int(o["mask_id"]) for o in p["objects"]})
                                 for n, p in physics.items()})


def export_scene(directory, destination, records, matrices):
    # Use the already exported scene: keep its original textures and resolution.
    visual = trimesh.load(directory / "predicted_scene.glb", force="scene", process=False)
    lookup = {int(r["mask_id"]): np.asarray(m) for r, m in zip(records, matrices)}
    seen = set()
    for node in visual.graph.nodes_geometry:
        match = re.match(r"object_(\d+)_", node)
        if match is None or int(match[1]) not in lookup:
            raise ValueError(f"Unmapped source GLB node: {node}")
        mid = int(match[1])
        matrix, geometry = visual.graph[node]
        visual.graph.update(frame_to=node, frame_from=visual.graph.base_frame,
                            matrix=lookup[mid] @ matrix, geometry=geometry)
        seen.add(mid)
    if seen != set(lookup):
        raise ValueError("Export GLB does not contain all retained objects")
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(visual.export(file_type="glb"))
    temporary.replace(destination)


def run_partition(items, gpu, config):
    os.environ["OMP_NUM_THREADS"] = "1"
    output = Path(config["output"])
    work = Path(config["scratch"]) / f"gpu_{gpu}"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["PHYS_WORLD_ENGINE_CACHE"] = str(work / "engine_cache")
    simulator, oracle = None, None
    rows = []
    try:
        for directory in map(Path, items):
            dest = output / directory.parent.name / directory.name
            dest.mkdir(parents=True, exist_ok=True)
            result_path = dest / "result.json"
            if result_path.exists():
                old = read_json(result_path)
                if old.get("status") == "complete" and old.get("version") == VERSION and (dest / "optimized_scene.glb").is_file():
                    rows.append(old)
                    continue
            started = time.monotonic()
            print(f"START GPU={gpu} {directory.name}", flush=True)
            try:
                data, gt_data, gt_bounds, source_root = load_pair(directory, config.get("clean_collisions", False))
                if simulator is None:
                    simulator = Simulator(work, gpu, config["isaac_python"])
                # Original scene contains exactly the generated retained IDs, plus architecture.
                gt_job = scene.baseline(gt_data, dict(mounts=[], removed=[], wall_ids=[]))
                gt_physics, _, _ = simulator.simulate(gt_data, gt_job)
                eligible = {int(o["mask_id"]) for o in gt_physics["objects"] if o["stable"]}
                if oracle is None:
                    from .relations import D3Oracle
                    oracle = D3Oracle(config["checkpoint"], f"cuda:{gpu}", config["batch_size"])
                from .relations import infer_forest
                relation_dir = work / "relations"
                shutil.rmtree(relation_dir, ignore_errors=True)
                forest = infer_forest(scene.inference_scene(data), oracle, relation_dir, save_images=False)
                def progress(name, p):
                    print(f"STEP GPU={gpu} {directory.name} {name} "
                          f"stable={sum(o['stable'] for o in p['objects'])}/{len(p['objects'])}", flush=True)
                job, before, after, selection = optimize(data, forest, simulator, progress)
                export_scene(directory, dest / "optimized_scene.glb", data["records"], job["matrices"])
                before_by = {int(o["mask_id"]): o for o in before["objects"]}
                after_by = {int(o["mask_id"]): o for o in after["objects"]}
                gt_by = {int(o["mask_id"]): o for o in gt_physics["objects"]}
                objects = []
                from pipeline.evaluation.metrics import box_metrics
                ious_before, ious_after = [], []
                for i, r in enumerate(data["records"]):
                    mid = int(r["mask_id"])
                    row = dict(mask_id=mid, object_id=r["object_id"], category=r["category"],
                               source_glb=r["source_glb"], eligible=mid in eligible,
                               exclusion_reason=None if mid in eligible else "unstable_in_filtered_original",
                               original=gt_by[mid], baseline=before_by[mid], optimized=after_by[mid],
                               delta_world=job["matrices"][i], pose=job["poses"][i],
                               parent=forest["nodes"][i]["parent"])
                    if mid in eligible:
                        b = box_metrics(np.asarray(r["full_bounds"]), np.asarray(gt_bounds[i]))["iou_b"]
                        a = box_metrics(load_mesh(r["source_glb"], np.asarray(job["matrices"][i])).bounds,
                                        np.asarray(gt_bounds[i]))["iou_b"]
                        row["iou_b"] = dict(before=b, after=a)
                        if b is not None and a is not None:
                            ious_before.append(b); ious_after.append(a)
                    objects.append(row)
                result = dict(version=VERSION, status="complete", group=directory.parent.name,
                              scene_id=directory.name, source=str(directory), source_root=str(source_root),
                              gpu=gpu, length=data["length"], retained_count=len(objects),
                              eligible_mask_ids=sorted(eligible),
                              excluded_original_unstable_mask_ids=sorted(set(gt_by)-eligible),
                              original=scored_metrics(gt_physics, set(gt_by)),
                              baseline=scored_metrics(before, eligible), optimized=scored_metrics(after, eligible),
                              iou_b=dict(before=float(np.mean(ious_before)), after=float(np.mean(ious_after)), objects=len(ious_before)) if ious_before else None,
                              protocol=before["protocol"],
                              collision_cleanup=bool(config.get("clean_collisions", False)),
                              reference_policy="All retained original foreground objects dynamic; original instability only gates scoring; excluded IDs stay in generated simulation and optimization",
                              generated_policy=job["policy"], optimization=selection,
                              relations=dict(nodes=forest["nodes"], oracle=forest["oracle"]),
                              objects=objects, elapsed_seconds=time.monotonic()-started,
                              optimized_scene="optimized_scene.glb")
                write_json(result_path, result)
                rows.append(result)
                print(f"DONE GPU={gpu} {directory.name} eligible={len(eligible)}/{len(objects)} "
                      f"stable={result['baseline']['stable_objects']}->{result['optimized']['stable_objects']} "
                      f"seconds={result['elapsed_seconds']:.1f}", flush=True)
                shutil.rmtree(work / "simulation", ignore_errors=True)
                shutil.rmtree(relation_dir, ignore_errors=True)
                del data, gt_data, gt_physics, before, after, forest, objects
                gc.collect()
            except Exception:
                result = dict(version=VERSION, status="failed", group=directory.parent.name,
                              scene_id=directory.name, source=str(directory), error=traceback.format_exc())
                write_json(result_path, result)
                rows.append(result)
                print(result["error"], flush=True)
    finally:
        if simulator is not None:
            simulator.close()
        if all(r["status"] == "complete" for r in rows):
            shutil.rmtree(work, ignore_errors=True)
    return rows


def aggregate(output, manifest):
    rows = [read_json(p) for p in sorted(output.glob("pipeline_*/*/result.json"))]
    floor_only = bool(rows) and all(r.get("collision_policy", {}).get("mode") == "original_floor_only" for r in rows)
    upfront = floor_only and all(r.get("excluded_objects_participate") is False for r in rows)
    groups = {}
    lines = ["# 物理优化结果", "", "只使用既有生成结果；未重新运行场景生成推理。", "",
             "先按生成结果 retained_mask_ids 过滤原场景前景，再对过滤后的原场景做物理仿真。原场景不稳定物体对应的生成物体在优化前后均不计分，无论生成物体是否稳定；这些物体仍参与生成场景碰撞。建筑始终静态。原场景前景全部动态，不添加安装约束。生成场景沿用 D3 识别的墙壁/天花板安装约束，固定件数量单独记录。", "",
             "120 Hz，静置 5 秒，施加相同水平小扰动后观察 2 秒。稳定：静置阶段最大位移 < 0.02L 且最大旋转 < 5°；跌落：下降 > 0.10L。L 为生成场景保留物体包围盒对角线中位数，原场景、优化前、优化后相同。", "",
             "| 数据集 | 完成/抽样 | 保留物体 | 原场景不稳定排除 | 计分物体 | 稳定率（物体加权）前→后 | 跌落率（物体加权）前→后 | 稳定率（场景等权）前→后 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    if floor_only:
        lines[2] = "本次仅忽略非地板静态建筑碰撞并重算指标；固定已有优化位姿、缩放、支撑关系和候选选择，未重新优化或运行生成推理。"
        lines[4] = "原场景、生成场景优化前和优化后均只保留原始地板资产碰撞（保留地板原有形状、厚度及范围）；墙壁、门窗、天花板、灯具等其余背景资产不参与碰撞。物体间碰撞及已有安装固定规则不变。原场景仍先按 retained_mask_ids 过滤，再在同一地板碰撞条件下重新确定稳定物体名单，优化前后使用同一名单计分。原有含建筑碰撞指标保存在 evaluation_with_architecture.json。"
    if upfront:
        lines[2] = "先按真值场景稳定性彻底排除物体，再从原有生成结果重新进行物理优化；未重跑场景生成推理。"
        lines[4] = "真值首先按生成结果 retained_mask_ids 过滤，并使用仅原始地板碰撞条件确定不稳定物体。删除后继续用真值验证并排除连锁失稳物体，直到剩余真值物体全部稳定；该名单在生成场景优化开始前固定。被排除物体不参与生成场景碰撞、支撑关系、优化目标、最终评估或 GLB 导出。原始地板完整保留，其余静态建筑不碰撞。L 只由最终保留的生成物体包围盒对角线中位数确定，优化前后固定。排除过程见 exclusion_manifest.json，修改前结果见 evaluation_before_upfront_exclusion.json。"
        lines[-2] = "| 数据集 | 完成/输入场景 | 生成保留（真值筛选前） | 真值不稳定排除 | 实际优化/计分物体 | 稳定率（物体加权）前→后 | 跌落率（物体加权）前→后 | 稳定率（场景等权）前→后 |"
    for group in sorted({r["group"] for r in manifest["scenes"]}):
        selected = [r for r in manifest["scenes"] if r["group"] == group]
        complete = [r for r in rows if r["group"] == group and r["status"] == "complete"]
        stats = dict(selected_scenes=len(selected), complete_scenes=len(complete),
                     retained_objects=sum(r["retained_count"] for r in complete),
                     active_objects=sum(r.get("active_count", r["retained_count"]) for r in complete),
                     scored_scenes=sum(bool(r["eligible_mask_ids"]) for r in complete),
                     excluded_original_unstable=sum(len(r["excluded_original_unstable_mask_ids"]) for r in complete))
        for arm in ["baseline", "optimized"]:
            n = sum(r[arm]["objects"] for r in complete)
            micro = dict(objects=n)
            for count, fraction in [("stable_objects", "stable_fraction"), ("fallen_objects", "fallen_fraction")]:
                micro[count] = sum(r[arm][count] for r in complete)
                micro[fraction] = micro[count]/n if n else None
            micro["fixed_objects"] = sum(r[arm]["fixed_objects"] for r in complete)
            for field in ["mean_max_drift_over_length", "mean_max_rotation_deg",
                          "perturb_mean_max_drift_over_length", "settled_last_second_fraction"]:
                micro[field] = sum(r[arm][field]*r[arm]["objects"] for r in complete
                                   if r[arm][field] is not None)/n if n else None
            macro = {}
            for field in ["stable_fraction", "fallen_fraction", "mean_max_drift_over_length", "mean_max_rotation_deg",
                          "perturb_mean_max_drift_over_length", "settled_last_second_fraction", "all_eligible_stable"]:
                vals = [r[arm][field] for r in complete if r[arm][field] is not None]
                macro[field] = float(np.mean(vals)) if vals else None
            stats[arm] = dict(micro=micro, macro=macro)
        ious = [r["iou_b"] for r in complete if r.get("iou_b")]
        niou = sum(r["objects"] for r in ious)
        stats["iou_b"] = dict(objects=niou, **{
            arm: dict(macro=float(np.mean([r[arm] for r in ious])) if ious else None,
                      micro=sum(r[arm]*r["objects"] for r in ious)/niou if niou else None)
            for arm in ["before", "after"]})
        groups[group] = stats
        def pair(weight, field):
            vals = [stats[a][weight][field] for a in ["baseline", "optimized"]]
            return " → ".join(f"{v:.2%}" if v is not None else "—" for v in vals)
        lines.append(f"| {group} | {len(complete)}/{len(selected)} | {stats['retained_objects']} | {stats['excluded_original_unstable']} | {stats['baseline']['micro']['objects']} | {pair('micro','stable_fraction')} | {pair('micro','fallen_fraction')} | {pair('macro','stable_fraction')} |")
    lines.extend(["", "补充指标使用同一有效物体名单，按物体加权；IoU-B 只作独立评分，不用于优化候选选择。", "",
                  "| 数据集 | 最大位移/L 的物体均值：前→后 | 最大旋转°的物体均值：前→后 | 扰动最大位移/L 的物体均值：前→后 | IoU-B：前→后 | 有效计分场景 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for group, stats in groups.items():
        def supplemental(field):
            return " → ".join(f"{stats[a]['micro'][field]:.4f}" if stats[a]['micro'][field] is not None else "—"
                              for a in ["baseline", "optimized"])
        iou = " → ".join(f"{stats['iou_b'][a]['micro']:.4f}" if stats['iou_b'][a]['micro'] is not None else "—"
                         for a in ["before", "after"])
        lines.append(f"| {group} | {supplemental('mean_max_drift_over_length')} | {supplemental('mean_max_rotation_deg')} | {supplemental('perturb_mean_max_drift_over_length')} | {iou} | {stats['scored_scenes']}/{stats['complete_scenes']} |")
    failures = [r for r in rows if r["status"] != "complete"]
    if failures:
        lines.extend(["", "失败场景："] + [f"- {r['scene_id']}: {r['error'].splitlines()[-1]}" for r in failures])
    cleaned = [r["scene_id"] for r in rows if r.get("collision_cleanup")]
    if cleaned:
        cleanup_label = "沿用既有碰撞网格清理设置的场景：" if upfront else "碰撞网格清理后重试成功的场景："
        lines.extend(["", cleanup_label + "、".join(cleaned) + "。仅清理原场景与生成场景临时碰撞网格的重复面、退化面和非流形边；最终 GLB 仍使用原有生成资产。"])
    lines.extend(["", "每个场景仅保存 optimized_scene.glb（原有纹理和分辨率）及 result.json（逐物体原场景/优化前/优化后指标、排除原因、世界坐标变换、支撑关系、候选选择）。未保存轨迹、视频、临时碰撞网格或压缩包。场景无有效计分物体时比率为 null，不纳入场景等权平均。"])
    if upfront:
        lines[-1] = "有有效物体的场景保存 optimized_scene.glb（只含保留物体，保持原有纹理和分辨率）及 result.json。全部排除的场景仅保存 result.json，指标为 null，不纳入场景等权平均。未保存轨迹、视频、临时碰撞网格或压缩包。"
    write_json(output / "metrics.json", dict(version=rows[0].get("evaluation_version", VERSION) if floor_only else VERSION,
                                             collision_policy="original_floor_only" if floor_only else "full_static_architecture",
                                             optimization_rerun=True if upfront else (False if floor_only else None),
                                             excluded_objects_participate=False if upfront else None,
                                             groups=groups, failed_scenes=failures,
                                             complete_scenes=sum(r["status"] == "complete" for r in rows)))
    (output / "SUMMARY.md").write_text("\n".join(lines)+"\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--counts", type=int, nargs=2, default=[60, 30])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--clean-collisions", action="store_true",
                        help="Repair duplicate/nonmanifold collision triangles symmetrically in original/prediction; keep visual asset unchanged")
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm/phys_opt_20261116"))
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "selection.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
    else:
        selected = []
        for group, count in zip(["pipeline_ours_gen_da3_v2", "pipeline_ours_art_da3"], args.counts):
            root = output.parent / group
            candidates = []
            for p in sorted(root.iterdir()):
                if not (p / "summary.json").is_file() or not (p / "predicted_scene.glb").is_file():
                    continue
                s = read_json(p / "summary.json")
                if s.get("objects") and s.get("alignment", {}).get("status") in (None, "complete", "disabled"):
                    candidates.append(p)
            rng = np.random.default_rng(args.seed + (0 if group.endswith("v2") else 1))
            picks = sorted(rng.choice(len(candidates), count, replace=False))
            selected.extend(dict(group=group, scene_id=candidates[i].name, source=str(candidates[i])) for i in picks)
        manifest = dict(version=VERSION, seed=args.seed, method="uniform random without replacement from sorted completed scenes; seed+1 for art", scenes=selected)
        write_json(manifest_path, manifest)
    items = [r["source"] for r in manifest["scenes"]]
    if args.retry_failed:
        items = [r["source"] for r in manifest["scenes"]
                 if (output / r["group"] / r["scene_id"] / "result.json").is_file()
                 and read_json(output / r["group"] / r["scene_id"] / "result.json").get("status") == "failed"]
    if args.smoke:
        items = [next(r["source"] for r in manifest["scenes"] if r["group"] == g)
                 for g in ["pipeline_ours_gen_da3_v2", "pipeline_ours_art_da3"]][:args.smoke]
    config = dict(output=str(output), scratch=str(args.scratch), checkpoint=str(DEFAULT_CHECKPOINT),
                  isaac_python="/data/jizy/tools/isaac_sim/python.sh", batch_size=args.batch_size,
                  clean_collisions=args.clean_collisions)
    partitions = [items[i::len(args.gpus)] for i in range(len(args.gpus))]
    with ProcessPoolExecutor(max_workers=len(args.gpus), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_partition, part, gpu, config)
                   for part, gpu in zip(partitions, args.gpus) if part]
        for future in as_completed(futures):
            future.result()
            aggregate(output, manifest)
    rows = aggregate(output, manifest)
    failures = [r for r in rows if r["status"] != "complete"]
    print(f"COMPLETE={len(rows)-len(failures)} FAILED={len(failures)} SELECTED={len(manifest['scenes'])}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
