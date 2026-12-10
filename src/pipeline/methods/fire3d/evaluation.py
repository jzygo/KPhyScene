"""Align and match all visible foreground objects, then exclude boundary pairs from scoring."""
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import trimesh

from depth_to_translation.data import filter_boundary_background_mask_ids
from multi_view_trellisv2_stage1.geometry import load_mesh_arrays
from multi_view_trellisv2_stage2.coordinates import mesh_vertices_world
from pipeline.artifacts.alignment import AlignedScene, _transform_glb
from pipeline.evaluation.alignment import METHOD, fit_scene_alignment
from pipeline.evaluation.metrics import _mesh
from pipeline.runtime.io import _json_dump
from .outputs import export_scene


def match_boxes(predicted, target):
    """Maximum total 3D AABB IoU, min(N, M) pairs, including zero IoUs."""
    p = np.asarray(predicted, dtype=np.float64).reshape(-1, 2, 3)
    q = np.asarray(target, dtype=np.float64).reshape(-1, 2, 3)
    intersection = np.maximum(np.minimum(p[:, None, 1], q[None, :, 1]) -
                              np.maximum(p[:, None, 0], q[None, :, 0]), 0).prod(-1)
    union = ((p[:, 1] - p[:, 0]).prod(-1)[:, None] +
             (q[:, 1] - q[:, 0]).prod(-1)[None] - intersection)
    iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    rows, cols = linear_sum_assignment(-iou)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols)]


def _transformed_bounds(meshes, matrix):
    return np.asarray([mesh.bounds * matrix[0, 0] + matrix[:3, 3] for mesh in meshes]).reshape(-1, 2, 3)


def _fit_scene(predicted, target, config, seed, device):
    """Reuse the shared four-DOF fitter with provisional geometric pairs.

    Pairings here only optimize one scene transform; GT identities are assigned
    afresh after that transform has actually been applied to every output mesh.
    """
    source_bounds = np.asarray([mesh.bounds for mesh in predicted])
    target_bounds = np.asarray([mesh.bounds for mesh in target])

    def score(matrix):
        pairs = match_boxes(_transformed_bounds(predicted, matrix), target_bounds)
        return float(np.mean([pair[2] for pair in pairs]))

    def enclosing_box(bounds):
        lower, upper = bounds[:, 0].min(0), bounds[:, 1].max(0)
        return trimesh.creation.box(extents=upper - lower).apply_translation((upper + lower) / 2)

    best = np.eye(4)
    before = best_score = score(best)
    metadata = {}
    # An anonymous whole-scene start helps when all original boxes are apart;
    # the identity start prevents surplus outliers from forcing this gauge.
    coarse, _ = fit_scene_alignment([enclosing_box(source_bounds)], [enclosing_box(target_bounds)],
                                     config, seed=seed, device=device)
    for start in (np.eye(4), coarse):
        current = start
        if score(current) > best_score:
            best, best_score = current, score(current)
        for _ in range(3):
            if best_score >= 1 - 1e-10:
                break
            pairs = match_boxes(_transformed_bounds(predicted, current), target_bounds)
            fitted, fit = fit_scene_alignment([predicted[i] for i, _, _ in pairs],
                [target[j] for _, j, _ in pairs], config, seed=seed, device=device,
                initial_transform=current)
            candidate_score = score(fitted)
            if candidate_score > best_score:
                best, best_score, metadata = fitted, candidate_score, fit
            if np.allclose(current, fitted, atol=1e-10):
                break
            current = fitted
    return best, {**metadata, "method": METHOD,
        "description": "one shared uniform scale and XYZ translation, rotation fixed to identity; final GT assignment after alignment",
        "scope": "entire predicted scene including background and unmatched predictions",
        "objective": "maximum one-to-one mean AABB IoU against all visible foreground GT using provisional pairs",
        "rotation_fixed": True, "degrees_of_freedom": 4,
        "uses_gt": True, "object_count": min(len(predicted), len(target)),
        "zero_union_iou": 0.0, "seed": int(seed),
        "scale": float(best[0, 0]), "translation": best[:3, 3].tolist(),
        "predicted_world_to_gt_world": best.tolist(),
        "iou_b_before": before, "iou_b_after": best_score}


def prepare_evaluation(sample, predictions, scene_dir, config, *, seed, device=None):
    started = time.perf_counter()
    dest = Path(scene_dir)
    masks = np.asarray(sample.dtt_sample.metadata["selected_masks"])
    visible = set(map(int, np.unique(masks)))
    visible_truth = sorted((obj for obj in sample.objects if obj.mask_id in visible),
                           key=lambda obj: int(obj.mask_id))
    foreground = [record for record in predictions if not record.get("is_background", False)]
    predicted = [_mesh(*load_mesh_arrays(record["world_glb"])) for record in foreground]
    target, gt_paths = [], []
    for obj in visible_truth:
        vertices, faces, path = mesh_vertices_world(sample, obj)
        target.append(_mesh(vertices, faces))
        gt_paths.append(path)
    matrix = np.eye(4)
    alignment = dict(method="none", description="dataset world coordinates, no fitted scene transform",
                     scale=1., predicted_world_to_gt_world=matrix.tolist())
    if config.enabled and predicted and target:
        matrix, alignment = _fit_scene(predicted, target, config, seed, device)
    # Transform every native output, including unscored predictions and room.
    scene_glb = dest / "predicted_scene.glb"
    if not np.allclose(matrix, np.eye(4), atol=1e-12):
        _transform_glb(scene_glb, matrix)
        for record in predictions:
            _transform_glb(Path(record["world_glb"]), matrix)
            if "object_to_world" in record:
                record["object_to_world"] = (matrix @ np.asarray(record["object_to_world"])).tolist()
        for mesh in predicted:
            mesh.apply_transform(matrix)
    for record in predictions:
        record["scene_alignment"] = str(dest / "alignment.json")
        metadata = Path(record["world_glb"]).parent / "metadata.json"
        if metadata.is_file():
            _json_dump(metadata, record)
    alignment.update(status="complete", elapsed_seconds=time.perf_counter() - started,
                     aligned_scene=str(scene_glb), matching_stage="after_alignment")
    _json_dump(dest / "alignment.json", alignment)
    _json_dump(dest / "predictions.json", dict(instance_source="fire3d", objects=predictions,
                                              scene_alignment=str(dest / "alignment.json")))

    pairs = match_boxes([mesh.bounds for mesh in predicted], [mesh.bounds for mesh in target])
    # Freeze the assignment before removing boundary GT and their predictions.
    boundary_ids = filter_boundary_background_mask_ids(masks, (obj.mask_id for obj in visible_truth))
    retained_truth = [obj for obj in visible_truth if obj.mask_id not in boundary_ids]
    matches, boundary_matches = [], []
    records, identities, matched_predicted, matched_target = [], [], [], []
    for i, j, iou in sorted(pairs, key=lambda pair: pair[1]):
        obj, prediction = visible_truth[j], foreground[i]
        match = dict(mask_id=int(obj.mask_id), object_id=str(obj.object_id),
                     prediction_id=prediction["prediction_id"], box_iou=iou)
        if obj.mask_id in boundary_ids:
            boundary_matches.append(match)
            continue
        matches.append(match)
        record = {**prediction, "mask_id": int(obj.mask_id), "object_id": str(obj.object_id),
                  "category": obj.record.get("category"), "scene_alignment": str(dest / "alignment.json")}
        records.append(record)
        identities.append(dict(mask_id=int(obj.mask_id), object_id=str(obj.object_id), category=record["category"],
                               predicted_mesh=prediction["world_glb"], gt_mesh=str(gt_paths[j])))
        matched_predicted.append(predicted[i])
        matched_target.append(target[j])
    by_gt = {match["mask_id"]: match for match in matches}
    assigned_indices = {i for i, _, _ in pairs}
    missing = [int(obj.mask_id) for obj in retained_truth if obj.mask_id not in by_gt]
    prediction_count = len(foreground) - len(boundary_matches)
    matching = dict(instance_source="fire3d", matching="maximum 3D AABB IoU one-to-one; no threshold",
        stage="after_alignment", matches=matches, matched_count=len(matches),
        boundary_matches=boundary_matches, visible_gt_count_before_filter=len(visible_truth),
        retained_gt_count=len(retained_truth), prediction_count=prediction_count,
        foreground_prediction_count=prediction_count, visible_gt_foreground_count=len(retained_truth),
        precision=len(matches) / prediction_count if prediction_count else 0.,
        recall=len(matches) / len(retained_truth) if retained_truth else 0.,
        native_prediction_count=len(predictions),
        unmatched_gt_mask_ids=missing, unreconstructed_mask_ids=missing,
        unmatched_prediction_ids=[r["prediction_id"] for i, r in enumerate(foreground) if i not in assigned_indices],
        background_prediction_ids=[r["prediction_id"] for r in predictions if r.get("is_background", False)],
        ground_truth_assignments=[by_gt.get(int(obj.mask_id), dict(mask_id=int(obj.mask_id),
            object_id=str(obj.object_id), prediction_id=None, box_iou=None)) for obj in retained_truth],
        unmatched_policy="unmatched predictions and GT count in the precision and recall denominators respectively. "
                         "Geometry metrics use retained pairs only.")
    _json_dump(dest / "matching.json", matching)
    evaluated_scene = dest / "evaluated_scene.glb"
    export_scene(matched_predicted, [str(r["mask_id"]) for r in records], evaluated_scene)
    output_filter = dict(schema_version=1, policy="match_all_visible_gt_then_filter_boundary_pairs",
        stage="after_matching_before_evaluation", boundary_filtered_mask_ids=sorted(boundary_ids),
        boundary_filtered_prediction_ids=[m["prediction_id"] for m in boundary_matches],
        inferred_object_count=len(foreground), output_object_count=len(records),
        removed_object_count=len(foreground) - len(records), full_scene=str(scene_glb),
        filtered_scene=str(evaluated_scene), retained_mask_ids=[r["mask_id"] for r in records],
        empty_reason="no_matched_fire3d_objects" if not records else None)
    _json_dump(dest / "output_filter.json", output_filter)
    geometry = (matched_predicted, matched_target, identities) if records else None
    return AlignedScene(records, geometry, scene_glb, alignment), output_filter, matching
