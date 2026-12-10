"""Compare multiple runs across five object/alignment settings in Markdown.

Run with PYTHONPATH=src python -m pipeline.evaluation.compare RUN [RUN ...].
Inputs can be run roots or individual scene directories. Reports include
original alignment, non-lighting refits, and raw predictions with evaluation
alignment undone. Source meshes/evaluations remain intact; resumable work is
saved under each scene's _comparison_cache directory by default.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from pipeline.evaluation.metrics import _mesh, _stats, box_metrics, surface_metrics
from pipeline.config import AlignmentConfig, PipelineConfig
from pipeline.evaluation.alignment import fit_scene_alignment
from pipeline.evaluation.comparison_cache import SceneComparisonCache, file_signature, remap_methods

BOX_KEYS = ("iou_b", "position_l2_m", "scale_l1_m", "scale_relative_l1", "scale_to_gt")
SURFACE_KEYS = ("cd_m", "cd_squared_m2", "nc")
KEYS = SURFACE_KEYS + BOX_KEYS
METRIC_LABELS = ("CD ↓", "CD² ↓", "NC ↑", "IoU-B ↑", "position_l2 ↓",
                 "scale_l1 ↓", "scale_relative_l1 ↓", "scale_to_gt（理想值 1）")
# key, short title, object records, scene scores, exclude lighting
MODES = (
    ("all", "全部·原对齐", "objects", "metrics", False),
    ("without_lighting", "非灯具·重对齐", "without_lighting_objects", "without_lighting_metrics", True),
    ("without_lighting_original", "非灯具·原对齐", "objects", "without_lighting_original_metrics", True),
    ("without_lighting_unaligned", "非灯具·无对齐", "unaligned_objects", "without_lighting_unaligned_metrics", True),
    ("all_unaligned", "全部·无对齐", "unaligned_objects", "unaligned_metrics", False),
)


def _read(path):
    return json.loads(Path(path).read_text())


def _identity(obj):
    return int(obj["mask_id"]), str(obj["object_id"])


def _objects(report):
    result = {}
    for obj in report["objects"]:
        key = _identity(obj)
        if key in result:
            raise ValueError(f"duplicate object identity: {key}")
        result[key] = obj
    return result


def _scan(root):
    """Index by scene_id, retaining actual paths even if directories differ."""
    reports, unavailable = {}, []
    directories = ([root] if (root / "evaluation.json").is_file() else
                   sorted(p for p in root.iterdir()
                          if p.is_dir() and not p.name.startswith(("_", "."))))
    for directory in directories:
        try:
            report = _read(directory / "evaluation.json")
            if report.get("status") != "complete":
                raise ValueError(f"evaluation status: {report.get('status')}")
            if not report.get("scene_id") or not report.get("subset"):
                raise ValueError("missing scene_id or subset")
            _objects(report)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unavailable.append({"scene_directory": str(directory), "reason": str(exc)})
            continue
        if report["scene_id"] in reports:
            raise ValueError(f"duplicate scene_id in {root}: {report['scene_id']}")
        reports[report["scene_id"]] = (directory, report)
    return reports, unavailable


def _protocol(report):
    subset = report.get("subset", "unknown")
    return ("process" if subset == "gen" else subset, report.get("distance_unit", "metre"),
            report.get("alignment", {}).get("method", "legacy_unspecified"))


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None


def _category(value):
    return str(value).strip().casefold() if value is not None else None


def _metric_stats(records, method_ids, *, paired):
    """Intersection mode uses identical finite samples for every method."""
    result = {}
    for key in KEYS:
        columns = {method: [] for method in method_ids}
        for record in records:
            values = {method: _finite(record["methods"].get(method, {}).get(key))
                      for method in method_ids}
            if paired and any(value is None for value in values.values()):
                continue
            for method, value in values.items():
                if value is not None:
                    columns[method].append(value)
        result[key] = {method: _stats(values) for method, values in columns.items()}
    return result


def _seed(seed, *parts):
    digest = hashlib.sha256(json.dumps(parts).encode()).digest()
    return np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")])


def _prediction_path(scene_dir, stored):
    path = Path(stored)
    # Prefer the requested run, even when it was copied from another location.
    if scene_dir.name in path.parts:
        index = path.parts.index(scene_dir.name)
        local = scene_dir.joinpath(*path.parts[index + 1:])
        if local.is_file():
            return local
    if not path.is_absolute():
        path = scene_dir / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _sample(scene_dir, report):
    candidates = list((scene_dir / "input").glob("*/scene_result.json"))
    candidates += [scene_dir / "input" / "scene_result.json"]
    index = scene_dir / "input_scene_index.json"
    if index.is_file():
        candidates += [Path(item["path"]) / "scene_result.json"
                       for item in _read(index)["scenes"] if item["scene_id"] == report["scene_id"]]
    for path in candidates:
        if path.is_file():
            scene = _read(path)
            if scene.get("scene_id") != report["scene_id"]:
                continue
            scene["_dtt_root"] = str(path.parent)
            return SimpleNamespace(scene=scene, subset=report["subset"],
                                   metadata={"scene_units_in_meters": scene.get("scene", {}).get("units_in_meters", 1.)})
    raise FileNotFoundError(f"GT scene_result.json unavailable for {scene_dir}")


def _comparison_cache(entries, *, enabled, refresh):
    """Fingerprint the actual local predictions, GT manifests/assets and reports."""
    dependencies, sets = [], []
    for _, directory, report in entries:
        files = [directory / "evaluation.json", directory / "input_scene_index.json"]
        for obj in report["objects"]:
            try:
                files.append(_prediction_path(directory, obj["predicted_mesh"]))
            except (OSError, KeyError):
                files.append(directory / obj.get("predicted_mesh", "__missing_prediction__"))
        manifest = None
        if enabled:
            try:
                sample = _sample(directory, report)
                manifest = sample.scene
                root = Path(manifest["_dtt_root"])
                files.append(root / "scene_result.json")
                for obj in manifest["objects"]:
                    model = obj.get("model", obj)
                    value = (model.get("path") or model.get("uri")) if isinstance(model, dict) else model
                    if value:
                        path = Path(str(value)).expanduser()
                        files.append(path if path.is_absolute() else root / path)
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Normal scene processing reports missing/invalid GT.
        dependencies.append({"directory": str(directory),
                             "evaluation_digest": hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest(),
                             "manifest_digest": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                             "files": [file_signature(path) for path in files]})
        sets.append(set(_objects(report)))
    selected = sorted(set.intersection(*sets))
    selection = {"objects": [list(key) for key in selected],
                 "nonlighting": [list(key) for key in selected
                                  if _category(_objects(entries[0][2])[key].get("category")) != "lighting"]}
    selection["original_alignment_matrices"] = []
    for _, _, report in entries:
        try:
            matrix = _original_alignment(report).tolist()
        except (ValueError, TypeError, KeyError):
            matrix = None
        selection["original_alignment_matrices"].append(matrix)
    return SceneComparisonCache([entry[1] for entry in entries], dependencies, selection,
                                enabled=enabled, refresh=refresh)


def _surface_metrics(predicted, target, count, rng, *, cache, key):
    cached = cache.get(["surface", *key]) if cache else None
    if cached is not None:
        return cached
    values = surface_metrics(predicted, target, count, rng)
    if cache and all(_finite(values.get(name)) is not None for name in SURFACE_KEYS):
        cache.put(["surface", *key], values)
    return values


def _check_bounds(mesh, expected, description):
    if not np.allclose(mesh.bounds, expected, atol=2e-5, rtol=2e-5):
        raise ValueError(f"{description}: mesh bounds differ from evaluation.json (stale mesh or wrong coordinates)")


def _bounds(obj, key):
    bounds = np.asarray(obj[key], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0]):
        raise ValueError(f"invalid {key}")
    return bounds


def _scene_metrics(identities, rows, indexed, meshes, method_ids, *, scene_id,
                   samples, seed, boxes_only, filtered, cache=None, frame="original"):
    if not identities:
        return {}
    selected = [rows[key] for key in identities]
    object_stats = _metric_stats(selected, method_ids, paired=True)
    metrics = {method: {} for method in method_ids}
    # Require the entire selected set for merged scene boxes and surfaces.
    if all(row["valid_bounds"] for row in selected):
        for method, objects in zip(method_ids, indexed):
            pred = np.stack([_bounds(objects[key], "predicted_bounds_m") for key in identities])
            gt = np.stack([_bounds(objects[key], "gt_bounds_m") for key in identities])
            pred_bounds = np.stack((pred[:, 0].min(0), pred[:, 1].max(0)))
            gt_bounds = np.stack((gt[:, 0].min(0), gt[:, 1].max(0)))
            box = box_metrics(pred_bounds, gt_bounds)
            metrics[method].update({key: _finite(box[key]) for key in BOX_KEYS})
    for method in method_ids:
        metrics[method]["iou_b"] = object_stats["iou_b"][method]["mean"]
    if not boxes_only and all(key in meshes for key in identities):
        gt = trimesh.util.concatenate([meshes[key][1] for key in identities])
        parts = (seed, scene_id, "scene", "without_lighting") if filtered else (seed, scene_id, "scene")
        values = [_surface_metrics(
            trimesh.util.concatenate([meshes[key][0][index] for key in identities]),
            gt, samples, np.random.default_rng(_seed(*parts)), cache=cache,
            key=["scene", frame, filtered, method_ids[index], samples, seed])
            for index in range(len(method_ids))]
        if any(_finite(value.get(key)) is None for value in values for key in SURFACE_KEYS):
            raise ValueError("nonfinite scene surface metrics")
        for method, value in zip(method_ids, values):
            metrics[method].update(value)
    return metrics


def _original_alignment(report):
    """Recover raw prediction coordinates before fitting absolute scale bounds."""
    alignment = report.get("alignment") or {}
    matrix = alignment.get("predicted_world_to_gt_world")
    if matrix is None:
        if alignment.get("method", "none") == "none":
            matrix = np.eye(4)
        elif "scale" in alignment and "translation" in alignment:
            matrix = np.eye(4)
            matrix[:3, :3] *= float(alignment["scale"])
            matrix[:3, 3] = alignment["translation"]
        else:
            raise ValueError("original scene alignment matrix is unavailable")
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.])):
        raise ValueError("invalid original scene alignment matrix")
    scale = float(matrix[0, 0])
    if scale <= 0 or not np.allclose(matrix[:3, :3], scale * np.eye(3)):
        raise ValueError("original evaluation alignment must be uniform scale/translation")
    return matrix


def _box_proxy(bounds):
    vertices = np.array([[bounds[x, 0], bounds[y, 1], bounds[z, 2]]
                         for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    return SimpleNamespace(bounds=bounds, vertices=vertices)


def _realign_nonlighting(identities, rows, indexed, meshes, method_ids, reports,
                        *, scene_id, samples, seed, boxes_only, cache=None):
    """Return independently aligned copies; never transform exported inputs."""
    if not all(rows[key]["valid_bounds"] for key in identities):
        raise ValueError("cannot align an incomplete or inconsistent non-lighting GT set")
    if not boxes_only and not all(key in meshes for key in identities):
        raise ValueError("cannot align an incomplete non-lighting mesh set")
    new_rows = {key: {**rows[key], "methods": {}} for key in identities}
    new_indexed = [{} for _ in method_ids]
    new_meshes = {} if boxes_only else {key: ([], meshes[key][1]) for key in identities}
    alignments = {}
    for index, (method, report) in enumerate(zip(method_ids, reports)):
        old = _original_alignment(report)
        inverse = np.linalg.inv(old)
        saved = (report.get("alignment") or {}).get("config") or {}
        options = {key: value for key, value in saved.items()
                   if key in AlignmentConfig.__dataclass_fields__}
        options.update(enabled=True, transform="scale_translation", backend="cpu")
        config = AlignmentConfig(**options)
        PipelineConfig(alignment=config).validate()
        if boxes_only:
            raw = [_box_proxy((_bounds(indexed[index][key], "predicted_bounds_m")
                               - old[:3, 3]) / old[0, 0]) for key in identities]
            target = [_box_proxy(_bounds(indexed[index][key], "gt_bounds_m")) for key in identities]
        else:
            raw = [meshes[key][0][index].copy().apply_transform(inverse) for key in identities]
            target = [meshes[key][1] for key in identities]
        fit_seed = int((report.get("alignment") or {}).get("seed", report.get("seed", seed)))
        fit_key = ["alignment", method, fit_seed, boxes_only]
        cached_fit = cache.get(fit_key) if cache else None
        if cached_fit is None:
            matrix, metadata = fit_scene_alignment(raw, target, config, seed=fit_seed,
                                                   initial_transform=old)
        else:
            metadata = cached_fit
            matrix = np.asarray(metadata["predicted_world_to_gt_world"], dtype=np.float64)
        correction = matrix @ inverse
        metadata.update(original_predicted_world_to_gt_world=old.tolist(),
                        exported_world_to_realigned_world=correction.tolist(),
                        iou_b_exported_before=float(np.mean([
                            box_metrics(_bounds(indexed[index][key], "predicted_bounds_m"),
                                        _bounds(indexed[index][key], "gt_bounds_m"))["iou_b"] or 0.0
                            for key in identities])),
                        fitted_objects=[{"mask_id": key[0], "object_id": key[1]} for key in identities])
        if boxes_only:
            metadata["final_verification"] = "float64 saved AABB corners; exact for uniform scale/translation"
        if cache and cached_fit is None:
            cache.put(fit_key, metadata)
        alignments[method] = metadata
        for key, gt in zip(identities, target):
            if boxes_only:
                pred_bounds = (_bounds(indexed[index][key], "predicted_bounds_m")
                               * correction[0, 0] + correction[:3, 3])
            else:
                pred = meshes[key][0][index].copy().apply_transform(correction)
                pred_bounds = pred.bounds
                new_meshes[key][0].append(pred)
            box = box_metrics(pred_bounds, gt.bounds)
            if box["iou_b"] is None:
                box["iou_b"] = 0.0
            values = {name: _finite(box[name]) for name in BOX_KEYS}
            if not boxes_only:
                values.update(_surface_metrics(pred, gt, samples,
                              np.random.default_rng(_seed(seed, scene_id, *key)), cache=cache,
                              key=["object", "realigned", method, *key, samples, seed]))
                if any(_finite(values.get(name)) is None for name in SURFACE_KEYS):
                    raise ValueError("nonfinite realigned object surface metrics")
            new_rows[key]["methods"][method] = values
            new_indexed[index][key] = box
    return new_rows, new_indexed, new_meshes, alignments


def _unalign_objects(identities, rows, indexed, meshes, method_ids, reports,
                     *, scene_id, samples, seed, boxes_only, cache=None):
    """Undo evaluation alignment without fitting any replacement transform."""
    matrices = [np.linalg.inv(_original_alignment(report)) for report in reports]
    raw_rows = {key: {**rows[key], "methods": {method: {} for method in method_ids}}
                for key in identities}
    raw_indexed = [{} for _ in method_ids]
    raw_meshes = {}
    for key in identities:
        if not rows[key]["valid_bounds"]:
            continue
        if key in meshes:
            raw_meshes[key] = ([pred.copy().apply_transform(matrix)
                               for pred, matrix in zip(meshes[key][0], matrices)], meshes[key][1])
        for index, (method, matrix) in enumerate(zip(method_ids, matrices)):
            bounds = (_bounds(indexed[index][key], "predicted_bounds_m")
                      * matrix[0, 0] + matrix[:3, 3])
            box = box_metrics(bounds, _bounds(indexed[index][key], "gt_bounds_m"))
            if box["iou_b"] is None:
                box["iou_b"] = 0.0
            raw_indexed[index][key] = box
            values = {name: _finite(box[name]) for name in BOX_KEYS}
            if not boxes_only and key in raw_meshes:
                pred, gt = raw_meshes[key][0][index], raw_meshes[key][1]
                values.update(_surface_metrics(pred, gt, samples,
                              np.random.default_rng(_seed(seed, scene_id, *key)), cache=cache,
                              key=["object", "unaligned", method, *key, samples, seed]))
                if any(_finite(values.get(name)) is None for name in SURFACE_KEYS):
                    raise ValueError("nonfinite unaligned object surface metrics")
            raw_rows[key]["methods"][method] = values
    return raw_rows, raw_indexed, raw_meshes


def _compare_scene(job):
    entries, samples, scene_samples, seed, boxes_only = job[:5]
    enabled, refresh = job[5:] if len(job) > 5 else (True, False)
    methods = [entry[0] for entry in entries]
    canonical = [f"method_{index}" for index in range(len(entries))]
    entries = [(method, directory, report) for method, (_, directory, report) in zip(canonical, entries)]
    cache = _comparison_cache(entries, enabled=enabled, refresh=refresh)
    key = ["result", samples, scene_samples, seed, boxes_only]
    result = cache.get(key)
    hit = result is not None
    if result is None:
        result = _compute_scene((entries, samples, scene_samples, seed, boxes_only), cache)
        # Failed scenes remain retryable, while successful work units survive.
        if not result["errors"]:
            cache.put(key, result)
    result = remap_methods(result, dict(zip(canonical, methods)))
    result["comparison_cache"] = {"hit": hit, "unit_hits": cache.hits,
                                  "unit_misses": cache.misses, "enabled": enabled}
    return result


def _compute_scene(job, cache):
    from multi_view_trellisv2_stage1.geometry import load_mesh_arrays
    from multi_view_trellisv2_stage2.coordinates import mesh_vertices_world

    entries, samples, scene_samples, seed, boxes_only = job
    method_ids = [entry[0] for entry in entries]
    directories = [entry[1] for entry in entries]
    reports = [entry[2] for entry in entries]
    indexed = [_objects(report) for report in reports]
    common = sorted(set.intersection(*(set(objects) for objects in indexed)))
    result = {"scene_id": reports[0]["scene_id"], "protocol": list(_protocol(reports[0])),
              "method_ids": method_ids, "object_count": len(common),
              "only_objects": {method: [list(key) for key in sorted(set(objects) - set(common))]
                               for method, objects in zip(method_ids, indexed)},
              "evaluation_files": [str(directory / "evaluation.json") for directory in directories],
              "objects": [], "metrics": {}, "without_lighting_metrics": {},
              "without_lighting_objects": [], "without_lighting_alignment": {},
              "without_lighting_original_metrics": {}, "unaligned_objects": [],
              "unaligned_metrics": {}, "without_lighting_unaligned_metrics": {}, "errors": []}
    gt_samples = gt_records = None
    if common and not boxes_only:
        try:
            gt_samples = [_sample(directory, report) for directory, report in zip(directories, reports)]
            gt_records = [_objects({"objects": sample.scene["objects"]}) for sample in gt_samples]
        except Exception as exc:
            result["errors"].append({"scope": "GT manifest", "reason": f"{type(exc).__name__}: {exc}"})
    meshes, rows = {}, {}
    for identity in common:
        originals = [objects[identity] for objects in indexed]
        categories = {_category(obj["category"]) for obj in originals if obj.get("category") is not None}
        row = {"mask_id": identity[0], "object_id": identity[1],
               "category": next((obj["category"] for obj in originals if obj.get("category") is not None), None)
                           if len(categories) == 1 else None,
               "valid_bounds": False,
               "methods": {method: {key: _finite(obj.get(key)) for key in BOX_KEYS}
                           for method, obj in zip(method_ids, originals)}}
        try:
            if len(categories) > 1:
                raise ValueError("GT categories differ between runs")
            bounds = [_bounds(obj, "gt_bounds_m") for obj in originals]
            for obj in originals:
                _bounds(obj, "predicted_bounds_m")
            if any(not np.allclose(bounds[0], value, atol=1e-6) for value in bounds[1:]):
                raise ValueError("GT bounds differ between runs")
            row["valid_bounds"] = True
        except Exception as exc:
            row["methods"] = {method: {} for method in method_ids}
            result["errors"].append({"mask_id": identity[0], "object_id": identity[1],
                                     "reason": f"{type(exc).__name__}: {exc}"})
        if row["valid_bounds"] and gt_records is not None:
            try:
                truths, predictions = [], []
                for index, (directory, obj) in enumerate(zip(directories, originals)):
                    record = gt_records[index][identity]
                    if record.get("category") is not None and row["category"] is not None:
                        if _category(record["category"]) != _category(row["category"]):
                            raise ValueError("GT category differs from evaluation.json")
                    vertices, faces, _ = mesh_vertices_world(gt_samples[index], SimpleNamespace(record=record))
                    gt = _mesh(vertices, faces)
                    _check_bounds(gt, obj["gt_bounds_m"], "GT")
                    truths.append(gt)
                    pred = _mesh(*load_mesh_arrays(_prediction_path(directory, obj["predicted_mesh"])))
                    _check_bounds(pred, obj["predicted_bounds_m"], "prediction")
                    predictions.append(pred)
                reference = truths[0]
                if any(gt.vertices.shape != reference.vertices.shape
                       or not np.allclose(gt.vertices, reference.vertices, atol=1e-6)
                       or not np.array_equal(gt.faces, reference.faces) for gt in truths[1:]):
                    raise ValueError("GT geometry differs between runs")
                values = [_surface_metrics(pred, reference, samples,
                          np.random.default_rng(_seed(seed, result["scene_id"], *identity)), cache=cache,
                          key=["object", "original", method, *identity, samples, seed])
                          for method, pred in zip(method_ids, predictions)]
                if any(_finite(value.get(key)) is None for value in values for key in SURFACE_KEYS):
                    raise ValueError("nonfinite object surface metrics")
                for method, value in zip(method_ids, values):
                    row["methods"][method].update(value)
                meshes[identity] = predictions, reference
            except Exception as exc:
                result["errors"].append({"mask_id": identity[0], "object_id": identity[1],
                                         "reason": f"{type(exc).__name__}: {exc}"})
                if str(exc).startswith("GT"):
                    row["valid_bounds"] = False
                    row["methods"] = {method: {} for method in method_ids}
        rows[identity] = row
        result["objects"].append(row)
    nonlighting = [key for key in common if _category(rows[key]["category"]) != "lighting"]
    result["nonlighting_object_count"] = len(nonlighting)
    result["unknown_category_count"] = sum(row["category"] is None for row in rows.values())
    if common:
        result["unaligned_objects"] = [
            {**rows[key], "methods": {method: {} for method in method_ids}} for key in common]
        try:
            raw_rows, raw_indexed, raw_meshes = _unalign_objects(
                common, rows, indexed, meshes, method_ids, reports, scene_id=result["scene_id"],
                samples=samples, seed=seed, boxes_only=boxes_only, cache=cache)
            result["unaligned_objects"] = [raw_rows[key] for key in common]
            for filtered, identities, field in (
                    (False, common, "unaligned_metrics"),
                    (True, nonlighting, "without_lighting_unaligned_metrics")):
                if filtered and identities == common:
                    result[field] = result["unaligned_metrics"]
                    continue
                result[field] = _scene_metrics(
                    identities, raw_rows, raw_indexed, raw_meshes, method_ids,
                    scene_id=result["scene_id"], samples=scene_samples, seed=seed,
                    boxes_only=boxes_only, filtered=filtered, cache=cache, frame="unaligned")
        except Exception as exc:
            result["errors"].append({"scope": "unaligned metrics",
                                     "reason": f"{type(exc).__name__}: {exc}"})
    for filtered, identities, field in ((False, common, "metrics"),
                                        (True, nonlighting, "without_lighting_metrics")):
        active_rows, active_indexed, active_meshes = rows, indexed, meshes
        if filtered:
            if not identities:
                continue
            # Failed refits have no scores, rather than inheriting stale alignment.
            result["without_lighting_objects"] = [
                {**rows[key], "methods": {method: {} for method in method_ids}} for key in identities]
            try:
                active_rows, active_indexed, active_meshes, metadata = _realign_nonlighting(
                    identities, rows, indexed, meshes, method_ids, reports,
                    scene_id=result["scene_id"], samples=samples, seed=seed, boxes_only=boxes_only, cache=cache)
                result["without_lighting_objects"] = [active_rows[key] for key in identities]
                result["without_lighting_alignment"] = metadata
            except Exception as exc:
                result["errors"].append({"scope": "non-lighting realignment",
                                         "reason": f"{type(exc).__name__}: {exc}"})
                continue
        try:
            result[field] = _scene_metrics(
                identities, active_rows, active_indexed, active_meshes, method_ids, scene_id=result["scene_id"],
                samples=scene_samples, seed=seed, boxes_only=boxes_only, filtered=filtered,
                cache=cache, frame="realigned" if filtered else "original")
        except Exception as exc:
            # A failing scene surface must never contribute a partial object set.
            result["errors"].append({"scope": field, "reason": f"{type(exc).__name__}: {exc}"})
            result[field] = _scene_metrics(
                identities, active_rows, active_indexed, active_meshes, method_ids, scene_id=result["scene_id"],
                samples=scene_samples, seed=seed, boxes_only=True, filtered=filtered)
    if nonlighting == common:
        result["without_lighting_original_metrics"] = result["metrics"]
    elif nonlighting:
        try:
            result["without_lighting_original_metrics"] = _scene_metrics(
                nonlighting, rows, indexed, meshes, method_ids, scene_id=result["scene_id"],
                samples=scene_samples, seed=seed, boxes_only=boxes_only, filtered=True, cache=cache)
        except Exception as exc:
            result["errors"].append({"scope": "non-lighting original alignment",
                                     "reason": f"{type(exc).__name__}: {exc}"})
            result["without_lighting_original_metrics"] = _scene_metrics(
                nonlighting, rows, indexed, meshes, method_ids, scene_id=result["scene_id"],
                samples=scene_samples, seed=seed, boxes_only=True, filtered=True)
    return result


def _group_metrics(scenes, method_ids, *, paired, mode):
    _, _, object_field, field, filtered = mode
    selected = [scene for scene in scenes
                if scene["nonlighting_object_count" if filtered else "object_count"]]
    objects = [obj for scene in selected
               for obj in scene[object_field] if not filtered or _category(obj["category"]) != "lighting"]
    scene_records = [{"methods": scene[field]} for scene in selected]
    return {"scene_count": {method: sum(method in scene["method_ids"] for scene in selected)
                            for method in method_ids},
            "object_count": {method: sum(method in obj["methods"] for obj in objects)
                             for method in method_ids},
            "scene_metrics": _metric_stats(scene_records, method_ids, paired=paired),
            "object_metrics": _metric_stats(objects, method_ids, paired=paired)}


def compare_runs(*run_dirs, samples=100000, scene_samples=100000, seed=0,
                 workers=1, boxes_only=False, scope="intersection", labels=None,
                 cache=True, refresh_cache=False):
    """Compare multiple runs; scope='per-run' aggregates each run's own set."""
    if len(run_dirs) == 1 and isinstance(run_dirs[0], (list, tuple)):
        run_dirs = tuple(run_dirs[0])
    if len(run_dirs) < 2:
        raise ValueError("provide at least two run or scene directories")
    if min(samples, scene_samples, workers) <= 0 or seed < 0:
        raise ValueError("sample counts/workers must be positive; seed must be nonnegative")
    if scope not in ("intersection", "per-run"):
        raise ValueError("scope must be intersection or per-run")
    roots = [Path(path).expanduser().resolve() for path in run_dirs]
    if len(set(roots)) != len(roots):
        raise ValueError("input directories must be distinct")
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
    if labels is None:
        names = [root.parent.name if (root / "evaluation.json").is_file() else root.name
                 for root in roots]
        labels = [name if names.count(name) == 1 else f"{name} ({index + 1})"
                  for index, name in enumerate(names)]
    else:
        labels = list(labels)
    if len(labels) != len(roots) or len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
        raise ValueError("labels must be nonempty, unique and match the number of inputs")
    method_ids = [f"run_{index}" for index in range(len(roots))]
    scanned = [_scan(root) for root in roots]
    reports = [entry[0] for entry in scanned]
    common_scenes = set.intersection(*(set(values) for values in reports))
    rejected, jobs = [], []
    if scope == "intersection":
        for scene_id in sorted(common_scenes):
            entries = [(method, *values[scene_id]) for method, values in zip(method_ids, reports)]
            if len({_protocol(entry[2]) for entry in entries}) != 1:
                rejected.append({"scene_id": scene_id, "reason": "distance unit, subset or alignment protocol mismatch"})
                continue
            jobs.append((entries, samples, scene_samples, seed, boxes_only, cache, refresh_cache))
    else:
        for method, values in zip(method_ids, reports):
            for scene_id in sorted(values):
                jobs.append(([(method, *values[scene_id])], samples, scene_samples, seed, boxes_only,
                             cache, refresh_cache))
    scenes = [None] * len(jobs)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    if pool:
        futures = {pool.submit(_compare_scene, job): index for index, job in enumerate(jobs)}
        results = ((futures[future], future.result()) for future in as_completed(futures))
    else:
        results = enumerate(map(_compare_scene, jobs))
    hits = 0
    try:
        for completed, (index, result) in enumerate(results, 1):
            scenes[index] = result
            hits += result["comparison_cache"]["hit"]
            if completed % 20 == 0 or completed == len(jobs):
                print(f"Compared {completed}/{len(jobs)} scene jobs (cached: {hits})", flush=True)
    finally:
        if pool:
            pool.shutdown()
    groups = []
    for protocol in sorted({tuple(scene["protocol"]) for scene in scenes}):
        selected = [scene for scene in scenes if tuple(scene["protocol"]) == protocol]
        groups.append({"protocol": dict(zip(("subset", "distance_unit", "alignment"), protocol)),
                       **{mode[0]: _group_metrics(selected, method_ids,
                                                 paired=scope == "intersection", mode=mode)
                          for mode in MODES}})
    coverage = {"common_complete_scenes": len(common_scenes), "rejected_scenes": rejected,
                "scenes_with_errors": sum(bool(scene["errors"]) for scene in scenes),
                "runs": {}}
    for method, values, scan_result in zip(method_ids, reports, scanned):
        selected = [scene for scene in scenes if method in scene["method_ids"]]
        objects = [obj for scene in selected for obj in scene["objects"]]
        coverage["runs"][method] = {
            "complete_scenes": len(values), "complete_objects": sum(len(report["objects"]) for _, report in values.values()),
            "selected_scenes": sum(bool(scene["object_count"]) for scene in selected),
            "selected_objects": len(objects),
            "surface_objects": sum(all(_finite(obj["methods"][method].get(key)) is not None
                                       for key in SURFACE_KEYS) for obj in objects),
            "nonlighting_scenes": sum(bool(scene["nonlighting_object_count"]) for scene in selected),
            "nonlighting_objects": sum(_category(obj["category"]) != "lighting" for obj in objects),
            "lighting_only_scenes": sum(scene["object_count"] > 0 and not scene["nonlighting_object_count"]
                                       for scene in selected),
            "unknown_category_objects": sum(scene["unknown_category_count"] for scene in selected),
            "outside_common_scenes": sorted(set(values) - common_scenes),
            "unavailable": scan_result[1]}
    return {"schema_version": 4, "created_at": datetime.now(timezone.utc).isoformat(),
            "runs": [{"id": method, "label": label, "path": str(root)}
                     for method, label, root in zip(method_ids, labels, roots)],
            "settings": {"scope": scope, "samples_per_object": samples, "samples_per_scene": scene_samples,
                         "seed": seed, "workers": workers, "boxes_only": boxes_only,
                         "cache_enabled": cache, "refresh_cache": refresh_cache,
                         "nonlighting_alignment": "refit shared scale_translation on selected non-lighting objects"},
            "coverage": coverage, "groups": groups, "scenes": scenes}


def _md(value):
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def write_reports(report, output):
    """Write Markdown only; accept a .md path or a legacy output directory."""
    output = Path(output).expanduser()
    if output.suffix.lower() == ".md":
        path = output
    elif output.is_dir() or not output.suffix:
        path = output / "report.md"
    else:
        raise ValueError("output must be a .md file or a directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    runs, settings = report["runs"], report["settings"]
    method_ids = [run["id"] for run in runs]
    local_time = datetime.fromisoformat(report["created_at"]).astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")
    lines = ["# 多方法重建指标对比", "", f"生成时间：{local_time}。",
             f"统计集合：{'共同场景、共同 GT 物体交集' if settings['scope'] == 'intersection' else '各方法自身有效场景与物体集合'}。",
             "", "## 输入目录", "", "| 方法 | 路径 |", "|---|---|"]
    for run in runs:
        lines.append(f"| {_md(run['label'])} | {_md(run['path'])} |")
    lines += ["", "## 有效样本与覆盖范围", "", "| 项目 | " + " | ".join(_md(run["label"]) for run in runs) + " |",
              "|---|" + "---:|" * len(runs)]
    coverage_fields = (("原有效场景", "complete_scenes"), ("原有效物体", "complete_objects"),
                       ("纳入场景", "selected_scenes"), ("纳入物体", "selected_objects"),
                       ("成功重算表面物体", "surface_objects"), ("排除灯具后场景", "nonlighting_scenes"),
                       ("排除灯具后物体", "nonlighting_objects"), ("仅灯具场景", "lighting_only_scenes"),
                       ("类别缺失物体（保留）", "unknown_category_objects"))
    for title, key in coverage_fields:
        lines.append(f"| {title} | " + " | ".join(str(report["coverage"]["runs"][method][key]) for method in method_ids) + " |")
    lines += ["", "## 统计口径", "",
              "- 仅使用完整评估。共同集合按 scene_id 与 GT (mask_id, object_id) 匹配，不依赖场景文件夹同名；各自集合模式分别汇总，不要求跨方法重建对象相同。",
              "- 场景 CD、CD²、NC 从所选物体合并表面重算；物体 CD、CD²、NC 从对应网格重算。CD² 是距离平方均值，不是 CD 均值的平方；NC 使用法线绝对点积。",
              "- 场景 IoU-B 是所选物体 IoU-B 的等权均值；场景位置、尺度指标基于合并网格 AABB。场景表跨场景等权，物体表直接跨物体等权。",
              "- 灯具按 category 的 Lighting 判定（忽略大小写和两端空格），预测与对应 GT 同时排除；仅灯具场景不计入排除灯具后的均值。未知类别保留并计数。",
              "- 全部·原对齐使用全部所选物体及导出网格中的旧评测对齐；非灯具·原对齐只排除灯具，保持同一旧变换。分组标签表示原始全物体协议。",
              "- 非灯具·无对齐、全部·无对齐：撤销导出网格中的旧评测对齐，不拟合任何新变换；GT 不变。模型的原生坐标与已有固定轴转换保留。物体和场景表面、包围盒都在撤销对齐后重算。",
              "- 非灯具·重对齐：先撤销旧对齐，再调用现有 fit_scene_alignment 对所选非灯具集合拟合整场景正统一尺度和三维平移；固定旋转，不做逐物体对齐。",
              "- 重新拟合沿用原 alignment.config 的尺度范围和搜索预算，使用 CPU；缺失配置时采用当前 AlignmentConfig 默认值。使用原对齐 seed（缺失时使用原评估 seed / 基础 seed）。旧变换作为候选保留。",
              "- 所有变换仅施加于内存中的预测副本，不改写原始网格、alignment.json 或 evaluation.json；每种口径分别汇总其对应坐标中的物体与场景指标。",
              "- 全物体包围盒读取原记录，场景包围盒从所选物体 bounds 重算。完整模式核对网格 bounds 与原评估，并检查跨方法 GT 一致性。",
              "- 共同集合中每项仅使用所有方法都有限的样本；各自集合独立筛选有限值。合法零值保留，失败与空场景不补零；缺失网格不以成功物体子集替代完整场景表面。",
              "- 不同数据集、长度单位和对齐协议分别分组。_m/_m2 是历史字段，3DFRONT 的值为源场景单位/其平方；scale_relative_l1 无量纲，scale_to_gt 是理想值为 1 的诊断系数。",
              f"- 每物体、每场景的预测和 GT 表面分别采样 {settings['samples_per_object']}、{settings['samples_per_scene']} 点；基础 seed={settings['seed']}。同一身份跨方法共享 seed，随机种子不包含方法标签。",
              "- 非灯具·重对齐在集合非空时均重新拟合，包括本来不含灯具的场景；失败不回退到旧分数。无对齐口径无法恢复旧变换时记录错误，不将已对齐分数当作无对齐分数。表格中的 n 为实际有效样本数。"]
    if settings["boxes_only"]:
        lines += ["", "**当前为 --boxes-only：未加载网格，使用保存的 AABB 角点重新对齐；统一尺度和平移下等价于完整顶点的包围盒目标。CD、CD²、NC 显示为 —。**"]
    sections = [(key, field, f"{title} / {level}") for key, title, _, _, _ in MODES
                for field, level in (("scene_metrics", "场景"), ("object_metrics", "物体"))]
    for group in report["groups"]:
        protocol = group["protocol"]
        lines += ["", "## " + _md(" / ".join(protocol.values())), ""]
        for selection, field, title in sections:
            lines += ["", f"### {title}", "", "| 指标 | " + " | ".join(_md(run["label"]) for run in runs) + " |",
                      "|---|" + "---:|" * len(runs)]
            for key, label in zip(KEYS, METRIC_LABELS):
                cells = []
                for method in method_ids:
                    stats = group[selection][field][key][method]
                    cells.append(f"{stats['mean']:.6f} (n={stats['count']})" if stats["mean"] is not None else "— (n=0)")
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## 排除灯具后的重新对齐记录", "",
              "新尺度与平移从原始预测坐标映射到 GT；导出网格的内存修正为 M_new × inverse(M_old)。IoU-B 前值使用原导出坐标，后值使用重新对齐坐标。", "",
              "| 场景 | 方法 | 非灯具数 | seed | 新尺度 | 新平移 XYZ | 原非灯具 IoU-B | 新非灯具 IoU-B |",
              "|---|---|---:|---:|---:|---|---:|---:|"]
    labels = {run["id"]: run["label"] for run in runs}
    for scene in report["scenes"]:
        for method, alignment in scene["without_lighting_alignment"].items():
            translation = ", ".join(f"{value:.9f}" for value in alignment["translation"])
            lines.append(f"| {_md(scene['scene_id'])} | {_md(labels[method])} | {alignment['object_count']} | "
                         f"{alignment['seed']} | {alignment['scale']:.9f} | {translation} | "
                         f"{alignment['iou_b_exported_before']:.6f} | {alignment['iou_b_after']:.6f} |")
    lines += ["", "## 排除与计算错误", "",
              f"共同完整场景数：{report['coverage']['common_complete_scenes']}；"
              f"协议不一致场景数：{len(report['coverage']['rejected_scenes'])}；"
              f"发生计算错误的场景任务数：{report['coverage']['scenes_with_errors']}。", ""]
    for run in runs:
        for entry in report["coverage"]["runs"][run["id"]]["unavailable"]:
            lines.append(f"- {_md(run['label'])} / {_md(entry['scene_directory'])}：{_md(entry['reason'])}")
    for entry in report["coverage"]["rejected_scenes"]:
        lines.append(f"- {_md(entry['scene_id'])}：{_md(entry['reason'])}")
    for scene in report["scenes"]:
        for error in scene["errors"]:
            lines.append(f"- {_md(scene['scene_id'])} / {_md(', '.join(run['label'] for run in runs if run['id'] in scene['method_ids']))}"
                         f" / {_md(error.get('object_id', error.get('scope', 'scene')))}：{_md(error['reason'])}")
    if not report["groups"]:
        lines += ["", "没有可纳入的场景，未生成指标均值。"]
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="two or more run roots or scene directories")
    parser.add_argument("--output", type=Path, help="Markdown file path")
    parser.add_argument("--output-dir", type=Path, help="legacy directory option; writes report.md")
    parser.add_argument("--labels", nargs="+", help="one unique column label per input")
    parser.add_argument("--scope", choices=("intersection", "per-run"), default="intersection")
    parser.add_argument("--samples-per-object", type=int, default=100000)
    parser.add_argument("--samples-per-scene", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--boxes-only", action="store_true", help="saved object boxes and merged scene AABBs only")
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument("--no-cache", action="store_true", help="do not read or write scene comparison caches")
    cache_options.add_argument("--refresh-cache", action="store_true", help="rebuild scene comparison caches")
    args = parser.parse_args(argv)
    if len(args.runs) < 2:
        parser.error("provide at least two run or scene directories")
    if args.output and args.output_dir:
        parser.error("choose only one of --output and --output-dir")
    if args.output and args.output.suffix.lower() != ".md":
        parser.error("--output must name a .md file")
    report = compare_runs(*args.runs, samples=args.samples_per_object, scene_samples=args.samples_per_scene,
                          seed=args.seed, workers=args.workers, boxes_only=args.boxes_only,
                          scope=args.scope, labels=args.labels,
                          cache=not args.no_cache, refresh_cache=args.refresh_cache)
    filename = "comparison__" + "__vs__".join(path.name for path in args.runs)
    if len(filename.encode("utf-8")) > 200:
        digest = hashlib.sha256("\n".join(str(path) for path in args.runs).encode()).hexdigest()[:12]
        filename = f"comparison__{len(args.runs)}_runs__{digest}"
    output = args.output or args.output_dir or args.runs[0].absolute().parent / (filename + ".md")
    path = write_reports(report, output)
    print(f"Report: {path}")
    has_objects = any(run["selected_objects"] for run in report["coverage"]["runs"].values())
    return 0 if has_objects and not report["coverage"]["scenes_with_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
