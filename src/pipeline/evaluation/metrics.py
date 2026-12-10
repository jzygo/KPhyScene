"""Score world-space exports, optionally prepared by shared scene alignment.

This module never fits transforms. The common worker aligns the complete scene
first and passes the same geometry/asset paths to evaluation and rendering.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from pipeline.config import EvaluationConfig


DEFINITIONS = {
    "scope": "generated objects retained by the shared post-inference output filter and their matching full, unclipped GT meshes; background, filtered and ungenerated objects excluded",
    "alignment": "none; exported dataset world coordinates used directly, without fitting rotation, translation or scale",
    "cd_m": "0.5 * (mean pred-to-GT nearest surface sample distance + mean GT-to-pred distance), metres",
    "cd_squared_m2": "same symmetric average of squared Euclidean distances, square metres",
    "nc": "symmetric mean absolute dot product of unit face normals at nearest surface samples",
    "iou_b": "per-object 3D AABB IoU in dataset world coordinates; scene score is the unweighted mean over valid object IoUs, not the whole-scene AABB IoU",
    "position_l2_m": "distance between exported generated mesh AABB centre and GT mesh AABB centre, metres",
    "scale_l1_m": "mean absolute difference of exported generated and GT AABB XYZ extents, metres",
    "scale_relative_l1": "mean abs(predicted extent / GT extent - 1) over nondegenerate GT axes",
    "scale_to_gt": "dot(predicted extents, GT extents) / dot(predicted extents, predicted extents); diagnostic uniform correction, never applied",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _mesh(vertices: Any, faces: Any) -> trimesh.Trimesh:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("evaluation mesh has empty faces or nonfinite vertices")
    # Degenerate triangles have neither area nor a meaningful normal. Drop
    # unreferenced vertices as well so they cannot distort the AABB metrics.
    mesh.update_faces(np.isfinite(mesh.area_faces) & (mesh.area_faces > 0))
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces) or not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("evaluation mesh has no positive-area triangles")
    return mesh


def _surface(mesh: trimesh.Trimesh, count: int, rng: np.random.Generator):
    # Explicit sampling also works with older trimesh versions whose surface
    # sampler lacks a seed argument, without touching NumPy's global RNG.
    areas = np.asarray(mesh.area_faces)
    ids = rng.choice(len(areas), size=count, p=areas / areas.sum())
    triangles = mesh.triangles[ids]
    uv = rng.random((count, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    points = triangles[:, 0] + uv[:, :1] * (triangles[:, 1] - triangles[:, 0])
    points += uv[:, 1:] * (triangles[:, 2] - triangles[:, 0])
    return points, np.asarray(mesh.face_normals)[ids]


def surface_metrics(predicted, target, count: int, rng: np.random.Generator) -> dict[str, float]:
    p, pn = _surface(predicted, count, rng)
    q, qn = _surface(target, count, rng)
    pd, pi = cKDTree(q).query(p)
    qd, qi = cKDTree(p).query(q)
    return {
        "cd_m": float(0.5 * (pd.mean() + qd.mean())),
        "cd_squared_m2": float(0.5 * (np.mean(pd**2) + np.mean(qd**2))),
        "nc": float(0.5 * (
            np.clip(np.abs(np.sum(pn * qn[pi], axis=1)), 0, 1).mean()
            + np.clip(np.abs(np.sum(qn * pn[qi], axis=1)), 0, 1).mean()
        )),
    }


def box_metrics(predicted: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """Bounding boxes must be recomputed from transformed mesh vertices."""
    p, q = np.asarray(predicted), np.asarray(target)
    pe, qe = p[1] - p[0], q[1] - q[0]
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    intersection = float(np.maximum(np.minimum(p[1], q[1]) - np.maximum(p[0], q[0]), 0).prod())
    union = float(pe.prod() + qe.prod() - intersection)
    valid = qe > 1.0e-12
    ratio = np.divide(pe, qe, out=np.full(3, np.nan), where=valid)
    return {
        "iou_b": intersection / union if union > 0 else None,
        "predicted_bounds_m": p.tolist(), "gt_bounds_m": q.tolist(),
        "predicted_center_m": pc.tolist(), "gt_center_m": qc.tolist(),
        "position_delta_m": (pc - qc).tolist(),
        "position_l2_m": float(np.linalg.norm(pc - qc)),
        "predicted_extents_m": pe.tolist(), "gt_extents_m": qe.tolist(),
        "scale_delta_m": (pe - qe).tolist(),
        "scale_ratio_xyz": [float(v) if np.isfinite(v) else None for v in ratio],
        "scale_l1_m": float(np.abs(pe - qe).mean()),
        "scale_relative_l1": float(np.abs(ratio[valid] - 1).mean()) if valid.any() else None,
        "scale_to_gt": float(pe @ qe / (pe @ pe)) if pe @ pe > 0 else None,
    }


def _stats(values) -> dict[str, Any]:
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {"count": int(len(values)), "mean": float(values.mean()),
            "median": float(np.median(values)), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max())}


_SURFACE_SCALARS = ("cd_m", "cd_squared_m2", "nc")
_OBJECT_SCALARS = ("iou_b", "position_l2_m", "scale_l1_m", "scale_relative_l1", "scale_to_gt")
_SCENE_SCALARS = _SURFACE_SCALARS + _OBJECT_SCALARS
_LENGTH_SCALARS = {"cd_m", "cd_squared_m2", "position_l2_m", "scale_l1_m"}


def _aggregate(records, keys):
    return {key: _stats(record.get(key) for record in records) for key in keys}


def load_evaluation_geometry(sample, records):
    """Load exported meshes and full GT once for shared alignment and scoring."""
    from multi_view_trellisv2_stage1.geometry import load_mesh_arrays
    from multi_view_trellisv2_stage2.coordinates import mesh_vertices_world

    objects_by_id = {(int(obj.mask_id), str(obj.object_id)): obj for obj in sample.objects}
    predicted, target, identities = [], [], []
    seen = set()
    for record in records:
        identity = (int(record["mask_id"]), str(record["object_id"]))
        if identity in seen:
            raise ValueError(f"duplicate generated object: {identity}")
        seen.add(identity)
        obj = objects_by_id[identity]
        # Evaluate exactly the exported (possibly decimated) geometry
        # present in predicted_scene.glb, including its node transforms.
        vertices, faces = load_mesh_arrays(record["world_glb"])
        predicted.append(_mesh(vertices, faces))
        vertices, faces, gt_path = mesh_vertices_world(sample, obj)
        target.append(_mesh(vertices, faces))
        identities.append({"mask_id": identity[0], "object_id": identity[1],
                           "category": record.get("category"),
                           "predicted_mesh": str(record["world_glb"]), "gt_mesh": str(gt_path)})
    if not predicted:
        raise ValueError("no generated objects to evaluate")
    return predicted, target, identities


def evaluate_scene(
    sample: Any,
    records: Sequence[Mapping[str, Any]],
    scene_dir: Path,
    config: EvaluationConfig,
    *,
    seed: int,
    geometry=None,
    alignment: Mapping[str, Any] | None = None,
    evaluated_scene: Path | None = None,
    output_filter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a scene report even if evaluation fails; never silently drop GT."""
    report: dict[str, Any] = {
        "schema_version": 5, "scene_id": sample.scene_id, "subset": sample.subset,
        "view_count": len(sample.view_indices), "seed": int(seed),
        "definitions": DEFINITIONS, "status": "failed",
        "surface_samples_per_scene": int(config.surface_samples),
        "distance_unit": sample.metadata.get("distance_unit", "metre"),
        "source": sample.metadata.get("source"),
    }
    if report["distance_unit"] != "metre":
        report["definitions"] = {
            key: value.replace("square metres", "squared source scene units").replace("metres", "source scene units")
            for key, value in DEFINITIONS.items()
        }
        report["distance_unit_note"] = (
            "Physical metre calibration is unavailable. Length fields retain their legacy _m/_m2 names "
            "but contain source scene units/squared source scene units."
        )
    if alignment is not None:
        report["definitions"] = {**report["definitions"],
                                 "alignment": alignment.get("description",
                                     "one shared GT-fitted scene transform before scoring; no per-object transforms"),
                                 "iou_b": DEFINITIONS["iou_b"] + "; zero-union boxes contribute zero"}
    scene_dir = Path(scene_dir)
    if output_filter is not None:
        report["output_filter"] = dict(output_filter)
    if not records and output_filter is not None and (output_filter.get("removed_object_count", 0)
                                                     or output_filter.get("empty_reason")):
        report.update(status="unavailable", reason=output_filter.get("empty_reason") or "all_outputs_filtered", metrics={},
                      objects=[], object_metrics={}, object_count=0, evaluated_mask_ids=[],
                      excluded_gt_mask_ids=sorted(int(obj.mask_id) for obj in sample.objects),
                      evaluated_scene=str(evaluated_scene or scene_dir / "predicted_scene.glb"))
        _write_json(scene_dir / "evaluation.json", report)
        return report
    try:
        predicted, target, identities = (geometry if geometry is not None
                                         else load_evaluation_geometry(sample, records))
        if [(int(r["mask_id"]), str(r["object_id"]), str(r["world_glb"])) for r in records] != [
            (i["mask_id"], i["object_id"], i["predicted_mesh"]) for i in identities
        ]:
            raise ValueError("cached evaluation geometry does not match object records")
        predicted_scene = trimesh.util.concatenate(predicted)
        target_scene = trimesh.util.concatenate(target)
        # Keep the scoring seed stable across evaluation protocol changes.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        scene_metrics = {
            **surface_metrics(predicted_scene, target_scene, config.surface_samples, rng),
            **box_metrics(predicted_scene.bounds, target_scene.bounds),
        }
        object_results = []
        for identity, pred_mesh, gt_mesh in zip(identities, predicted, target):
            object_results.append({
                **identity,
                **box_metrics(pred_mesh.bounds, gt_mesh.bounds),
            })
        if alignment is not None:
            for item in object_results:
                if item["iou_b"] is None:
                    item["iou_b"] = 0.0
        object_metrics = _aggregate(object_results, _OBJECT_SCALARS)
        # CD/NC above score the merged scene surface. IoU-B instead scores
        # matched objects equally, independent of their sizes and spacing.
        scene_metrics["iou_b"] = object_metrics["iou_b"]["mean"]
        scene_metrics["iou_b_valid_object_count"] = object_metrics["iou_b"]["count"]
        report.update({
            "status": "complete",
            "alignment": dict(alignment) if alignment is not None else {
                "method": "none", "scale": 1.0,
                "predicted_world_to_gt_world": np.eye(4).tolist()},
            "evaluated_scene": str(evaluated_scene or scene_dir / "predicted_scene.glb"),
            "metrics": scene_metrics,
            "object_count": len(object_results), "objects": object_results,
            "object_metrics": object_metrics,
            "evaluated_mask_ids": [item["mask_id"] for item in object_results],
            "excluded_gt_mask_ids": sorted({int(obj["mask_id"]) for obj in sample.scene.get("objects", [])
                                              if "mask_id" in obj} - {item["mask_id"] for item in object_results}),
        })
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(scene_dir / "evaluation.json", report)
        raise
    _write_json(scene_dir / "evaluation.json", report)
    return report


def summarize_evaluations(
    output_dir: Path, *, current_scenes: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize the whole folder, overriding stale reports of current tasks.

    Only the scheduler writes this file, so parallel workers never race on it.
    Current pending/failed tasks override an older successful scene report.
    """
    output_dir = Path(output_dir)
    scenes: dict[str, Any] = {}
    for path in sorted(output_dir.glob("*/evaluation.json")):
        if current_scenes is not None and path.parent.name in current_scenes:
            continue
        try:
            scenes[path.parent.name] = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            scenes[path.parent.name] = {"scene_id": path.parent.name, "status": "failed", "error": str(exc)}
    scenes.update(current_scenes or {})
    # Older scene reports stored whole-scene AABB IoU in metrics.iou_b.
    # Reconstruct the scene score from object records so folder summaries
    # never mix the two definitions. Source evaluation.json files are intact.
    for scene_id, item in list(scenes.items()):
        if item.get("status") == "complete":
            # Omit legacy per-object CD/NC from both nested records and
            # aggregates in the new summary, without rewriting source files.
            object_records = [
                {key: value for key, value in obj.items() if key not in _SURFACE_SCALARS}
                for obj in item["objects"]
            ]
            object_metrics = _aggregate(object_records, _OBJECT_SCALARS)
            iou = object_metrics["iou_b"]
            scenes[scene_id] = {
                **item,
                "objects": object_records,
                "object_metrics": object_metrics,
                "definitions": {**item.get("definitions", DEFINITIONS),
                                "iou_b": DEFINITIONS["iou_b"] + (
                                    "; zero-union boxes contribute zero"
                                    if item.get("alignment", {}).get("zero_union_iou") == 0 else "")},
                "metrics": {**item["metrics"], "iou_b": iou["mean"],
                            "iou_b_valid_object_count": iou["count"]},
            }
    complete = [item for item in scenes.values() if item.get("status") == "complete"]
    objects = [obj for item in complete for obj in item["objects"]]
    units = sorted({item.get("distance_unit", "metre") for item in complete})
    # Old ICP reports may remain in the output directory after a partial rerun.
    # Their scores cannot be averaged with unaligned world-space scores.
    def alignment_method(item):
        return item.get("alignment", {}).get("method", "legacy_unspecified")

    methods = sorted({alignment_method(item) for item in complete})
    by_alignment = {}
    for method in methods:
        group = [item for item in complete if alignment_method(item) == method]
        group_units = sorted({item.get("distance_unit", "metre") for item in group})
        by_alignment[method] = {
            "scene_count": len(group),
            "distance_units": group_units,
            "scene_metrics": _aggregate([item["metrics"] for item in group], _SCENE_SCALARS),
            "object_metrics": _aggregate([obj for item in group for obj in item["objects"]], _OBJECT_SCALARS),
        }
        if len(group_units) > 1:
            for section in ("scene_metrics", "object_metrics"):
                for key in _LENGTH_SCALARS.intersection(by_alignment[method][section]):
                    by_alignment[method][section][key] = {
                        **_stats([]), "unavailable_reason": "mixed_distance_units"}
    by_unit = {}
    for unit in units:
        group = [item for item in complete if item.get("distance_unit", "metre") == unit]
        by_unit[unit] = {
            "scene_count": len(group),
            "scene_metrics": _aggregate([item["metrics"] for item in group], _SCENE_SCALARS),
            "object_metrics": _aggregate([obj for item in group for obj in item["objects"]], _OBJECT_SCALARS),
        }
        if len({alignment_method(item) for item in group}) > 1:
            for section in ("scene_metrics", "object_metrics"):
                for key in by_unit[unit][section]:
                    by_unit[unit][section][key] = {
                        **_stats([]), "unavailable_reason": "mixed_alignment_methods; see by_alignment_method"}
    report = {
        "schema_version": 4, "definitions": DEFINITIONS,
        "scene_count": len(scenes), "evaluated_scene_count": len(complete),
        "unavailable_scene_count": len(scenes) - len(complete), "object_count": len(objects),
        "scene_metrics": _aggregate([item["metrics"] for item in complete], _SCENE_SCALARS),
        "object_metrics": _aggregate(objects, _OBJECT_SCALARS),
        "distance_units": units,
        "by_distance_unit": by_unit,
        "alignment_methods": methods,
        "by_alignment_method": by_alignment,
        "aggregation": "scene_metrics weights each scene equally; object_metrics weights each object equally; unavailable values excluded with explicit counts",
        "scenes": [scenes[key] for key in sorted(scenes)],
    }
    if len(units) > 1:
        # Dimensionless IoU/NC/relative errors can be combined. Lengths in
        # normalized 3DFRONT units and physical metres cannot be averaged.
        for section in ("scene_metrics", "object_metrics"):
            for key in _LENGTH_SCALARS.intersection(report[section]):
                report[section][key] = {**_stats([]), "unavailable_reason": "mixed_distance_units; see by_distance_unit"}
    if len(methods) > 1:
        for section in ("scene_metrics", "object_metrics"):
            for key in report[section]:
                report[section][key] = {
                    **_stats([]), "unavailable_reason": "mixed_alignment_methods; see by_alignment_method"}
    if methods != ["none"]:
        report["definitions"] = {**DEFINITIONS,
                                 "alignment": "see alignment_methods and each scene's alignment metadata"}
    # GT-mask assignments are not detector precision/recall measurements.
    coverage = [item["instance_matching"] for item in complete if "instance_matching" in item
                and item["instance_matching"].get("instance_source") != "gt"]
    if coverage:
        matched = sum(item["matched_count"] for item in coverage)
        predicted = sum(item["foreground_prediction_count"] for item in coverage)
        visible = sum(item["visible_gt_foreground_count"] for item in coverage)
        report["instance_coverage"] = dict(
            matched_objects=matched, predicted_foreground_objects=predicted,
            visible_gt_foreground_objects=visible, precision=matched / predicted if predicted else 0.,
            recall=matched / visible if visible else 0.,
            scope="successful scenes with predicted-instance matching only; failures remain in scenes")
    _write_json(output_dir / "evaluation_summary.json", report)
    return report
