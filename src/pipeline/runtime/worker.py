"""Scene lifecycle shared by every reconstruction method."""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np

from pipeline.config import config_from_dict
from pipeline.artifacts.alignment import align_scene
from pipeline.artifacts.filtering import filter_scene_outputs
from pipeline.contracts import MethodContext, SceneTask
from pipeline.datasets.scene import prepare_source, prepare_inputs, evaluation_sample
from pipeline.evaluation.metrics import evaluate_scene
from pipeline.evaluation.matching import validate_object_records
from pipeline.methods import load_method, requirements
from pipeline.rendering.runner import _render_scene
from pipeline.runtime.io import _json_dump, _save_selected_rgb
from pipeline.runtime.timing import _InferenceTimer


def run_scene(context):
    config, task, dest = context.config, context.task, context.scene_dir
    started = time.perf_counter()
    deferred_metadata = config.method == "codex"
    source = prepare_source(config, task, dest)
    selected_rgb = None if deferred_metadata else _save_selected_rgb(dest, source.frames)
    inputs = prepare_inputs(source, requirements(config.method), config, task, context.device, context.timer)
    preparation = dict(scene_id=source.scene_id, subset=source.subset, method=config.method,
                       depth_source=config.inference.depth_source, camera_source=config.depth.camera_source,
                       view_indices=list(source.view_indices), view_count=len(source.frames),
                       view_selection=source.selection, selected_rgb=selected_rgb,
                       required_inputs=sorted(requirements(config.method).modalities),
                       da3_checkpoint=config.depth.da3_checkpoint if config.inference.depth_source == "da3" else None)
    if inputs.depth is not None and inputs.depth.source == "da3":
        preparation["depth_calibration"] = inputs.depth.metadata["depth_calibration"]
    if not deferred_metadata:
        _json_dump(dest / "preparation.json", preparation)
    result = load_method(config.method).run(inputs, context)
    del inputs
    if deferred_metadata:
        if result is None and config.codex.prepare_only:
            return {"status": "prepared"}
        # Source paths and the task identity become public only after the Codex
        # process has exited and the observation audit/import have succeeded.
        preparation["selected_rgb"] = [dict(
            view_index=int(frame["view_index"]),
            source=str(frame["rgb"]["path"]),
            selected_rgb=str(dest / "selected_rgb" / f"view_{int(frame['view_index']):04d}.png"))
            for frame in source.frames]
        _json_dump(dest / "task.json", task.to_dict())
    preparation.update(result.preparation)
    _json_dump(dest / "preparation.json", preparation)
    sample = evaluation_sample(source)
    aligned = None
    if config.method == "fire3d":
        from pipeline.methods.fire3d.evaluation import prepare_evaluation
        aligned, output_filter, matching = prepare_evaluation(
            sample, result.records, dest, config.alignment, seed=task.seed, device=context.device)
        result.records = aligned.records
        result.evaluation_metadata["instance_matching"] = matching
        validate_object_records(result.records, sample.objects)
    else:
        validate_object_records(result.records, sample.objects)
        result.records, output_filter = filter_scene_outputs(
            sample, result.records, dest,
            preserve_filtered_assets=config.method not in {"midi", "three_d_fixer", "scenegen", "codex"})
    preparation.update(output_filter=output_filter, object_count=len(result.records),
                       boundary_mask_filter_applied=True,
                       boundary_mask_filter_stage=output_filter["stage"],
                       boundary_filtered_mask_ids=output_filter["boundary_filtered_mask_ids"])
    _json_dump(dest / "preparation.json", preparation)
    if config.method == "scenegen" and result.records:
        from pipeline.methods.scenegen.adapter import calibrate_scene
        result.evaluation_metadata["coordinate_export"] = calibrate_scene(sample, result.records, dest)
    if config.method != "fire3d" and config.alignment.enabled and result.records:
        aligned = align_scene(sample, result.records, dest, config.alignment, seed=task.seed,
                              device=context.device)
        result.records = aligned.records
        if deferred_metadata:
            from pipeline.methods.codex.outputs import save_aligned_transforms
            save_aligned_transforms(result.records)
    evaluation_started = time.perf_counter()
    try:
        evaluation = evaluate_scene(
            sample, result.records, dest, config.evaluation, seed=task.seed,
            geometry=aligned.geometry if aligned else None,
            alignment=aligned.metadata if aligned else None,
            evaluated_scene=(dest / "evaluated_scene.glb" if config.method == "fire3d"
                             else aligned.scene_glb if aligned else None),
            output_filter=output_filter,
        )
    finally:
        report_path = dest / "evaluation.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            report.update(method=config.method, depth_source=config.inference.depth_source,
                          camera_source=config.depth.camera_source, **result.evaluation_metadata)
            _json_dump(report_path, report)
    evaluation_seconds = time.perf_counter() - evaluation_started
    if aligned:
        aligned.geometry = None  # Release large GT/prediction arrays before rendering.
    # Commit inference and evaluation before optional visualization. A failed
    # renderer must not discard metrics, object records or inference timings.
    renderable = bool(result.records or (config.method == "fire3d" and preparation.get("predicted_object_count", 0)))
    summary = {
        **preparation, "task": task.to_dict(), "checkpoints": result.checkpoints,
        "objects": result.records,
        "render": dict(enabled=bool(config.render.enabled and renderable), status="pending"),
        "evaluation": dict(path=str(dest / "evaluation.json"), status=evaluation["status"], metrics=evaluation["metrics"]),
        "alignment": aligned.metadata if aligned else {"method": "none"},
        "alignment_seconds": aligned.metadata["elapsed_seconds"] if aligned else 0.0,
        "evaluation_seconds": evaluation_seconds, **context.timer.to_dict(),
        "inference_timing_scope": result.evaluation_metadata.get("inference_timing_scope", "model_calls_only"),
        "elapsed_seconds": time.perf_counter() - started,
        "inference_status": "complete", "status": "evaluated",
    }
    _json_dump(dest / "summary.json", summary)
    if deferred_metadata:
        # Render-manifest generation normally rewrites selected_masks. Preserve
        # the same sanitized masks the agent actually saw, including with --skip-render.
        from pipeline.methods.codex.inputs import selected_masks
        sample.dtt_sample.metadata["selected_masks"] = selected_masks(
            source, sample.dtt_sample.metadata["selected_masks"])[0]
    try:
        render = (_render_scene(config, dest, sample, result.records, physical_gpu=context.physical_gpu,
                                scene_glb=aligned.scene_glb if aligned else None)
                  if renderable else dict(enabled=False, reason="all_outputs_filtered"))
        summary.update(status="complete", render={
            **render, "status": "complete" if render.get("enabled", True) else "disabled"})
    except Exception as exc:
        summary.update(status="render_failed", render=dict(
            enabled=True, status="failed", backend="isaac_sim",
            error=f"{type(exc).__name__}: {exc}", log=str(dest / "isaac_render.log")))
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - started
        _json_dump(dest / "summary.json", summary)
        _json_dump(dest / "render_status.json", dict(scene_id=source.scene_id, **summary["render"]))


def _run_worker(payload_path):
    import torch

    payload = json.loads(Path(payload_path).read_text())
    config = config_from_dict(payload["config"])
    task = SceneTask(**payload["task"])
    limit = requirements(config.method).max_views
    if task.scene_id.startswith("3DFRONT__"):
        limit = 1
    if limit and task.view_count > limit:
        raise ValueError(f"selected dataset/method supports at most {limit} views")
    cpu_preparation = config.method == "codex" and config.inference.depth_source == "gt"
    if not torch.cuda.is_available() and not cpu_preparation:
        raise RuntimeError("pipeline inference requires CUDA")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(task.seed)
    np.random.seed(task.seed % (2**32))
    torch.manual_seed(task.seed)
    torch.cuda.manual_seed_all(task.seed)
    dest = Path(config.paths.output_dir) / task.scene_id
    if dest.exists():
        if not payload.get("overwrite", False):
            raise FileExistsError(f"scene output already exists: {dest}; pass --overwrite to replace it")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if config.method != "codex":
        _json_dump(dest / "task.json", task.to_dict())
    run_scene(MethodContext(config, task, dest, device, _InferenceTimer(device), int(payload["physical_gpu"])))


def _worker_entry(payload_path: str) -> int:
    try:
        _run_worker(payload_path)
        return 0
    except Exception:
        payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
        output = Path(payload["config"]["paths"]["output_dir"])
        task = payload["task"]
        _json_dump(
            output / "_tasks" / f"{int(task['ordinal']):04d}_{task['scene_id']}.error.json",
            {"task": task, "traceback": traceback.format_exc()},
        )
        traceback.print_exc()
        return 1
