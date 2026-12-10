"""One live scene worker per physical GPU; no model loading here."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Sequence
import os
import json
import sys
import time
import subprocess
import numpy as np
from pipeline.config import PipelineConfig
from pipeline.contracts import SceneTask
from pipeline.runtime.io import _json_dump

def _parse_gpu_ids(value: str | None) -> list[str]:
    ids = [item.strip() for item in str(value or "").split(",") if item.strip()]
    if not ids or any(not item.isdigit() for item in ids):
        raise ValueError("--gpus must be a comma-separated list such as 3,4,5")
    if len(set(ids)) != len(ids):
        raise ValueError("--gpus cannot contain duplicate GPU ids")
    return ids


def _record_task_metrics(output, task, manifest, *, status, exit_code, elapsed_seconds, run_started_ns):
    """Persist worker wall time and available Codex counters, including failures."""
    record = dict(status=status, worker_exit_code=exit_code, elapsed_seconds=elapsed_seconds,
                  timing_scope="worker launch to exit detection (includes startup/preparation/evaluation/rendering)",
                  codex_status="not_reported" if manifest["method"] == "codex" else "not_applicable",
                  codex_elapsed_seconds=None, token_usage=None)
    if status == "prepared":
        record["codex_status"] = "not_run"
    elif manifest["method"] == "codex":
        path = output / task.scene_id / "code/usage.json"
        try:
            if path.stat().st_mtime_ns >= run_started_ns:
                usage = json.loads(path.read_text(encoding="utf-8"))
                record.update(codex_status=usage["status"], codex_elapsed_seconds=usage["elapsed_seconds"],
                              token_usage=usage["token_usage"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    manifest["task_metrics"][task.scene_id] = record
    _json_dump(output / "_tasks" / f"{int(task.ordinal):04d}_{task.scene_id}.metrics.json",
               dict(task=task.to_dict(), **record))
    _json_dump(output / "run_manifest.json", manifest)


def _schedule(
    config: PipelineConfig,
    tasks: Sequence[SceneTask],
    gpu_ids: Sequence[str],
    *,
    overwrite: bool,
) -> int:
    from pipeline.evaluation.metrics import summarize_evaluations

    output = Path(config.paths.output_dir or config.default_output_dir()).absolute()
    config.paths.output_dir = str(output)
    prepare_only = config.method == "codex" and config.codex.prepare_only
    existing = [task.scene_id for task in tasks if (output / task.scene_id).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"scene outputs already exist: {existing}; pass --overwrite to replace them")
    previous = output / "config_resolved.json"
    if previous.is_file():
        saved = json.loads(previous.read_text())
        old_identity = (saved.get("method", "ours"), saved.get("inference", {}).get("depth_source", "gt"), saved.get("depth", {}))
        identity = (config.method, config.inference.depth_source, config.to_dict()["depth"])
        if old_identity != identity:
            raise ValueError("output directory contains a different method/depth configuration; use another --output-dir")
    task_dir = output / "_tasks"
    log_dir = output / "_logs"
    task_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    _json_dump(output / "config_resolved.json", config.to_dict())
    run_manifest = {
        "method": config.method, "depth_source": config.inference.depth_source,
        "gpus": list(gpu_ids),
        "tasks": [task.to_dict() for task in tasks],
        # Filled from scene summaries even when rendering fails. ``null`` means
        # no completed inference timing was recorded.
        "scene_inference_seconds": {
            task.scene_id: None for task in tasks
        },
        "task_metrics": {task.scene_id: dict(status="pending", elapsed_seconds=None,
                                             codex_elapsed_seconds=None, token_usage=None) for task in tasks},
    }
    _json_dump(output / "run_manifest.json", run_manifest)
    evaluation_results = {
        task.scene_id: {"scene_id": task.scene_id, "status": "pending"}
        for task in tasks
    }
    if not prepare_only:
        summarize_evaluations(output, current_scenes=evaluation_results)
    run_started_ns = time.time_ns()
    pending = list(tasks)
    free = list(gpu_ids)
    active: dict[subprocess.Popen, tuple[str, SceneTask, Any]] = {}
    failures: list[str] = []
    task_started = {}
    try:
        while pending or active:
            while pending and free:
                task = pending.pop(0)
                gpu = free.pop(0)
                payload_path = task_dir / f"{task.ordinal:04d}_{task.scene_id}.json"
                _json_dump(
                    payload_path,
                    {
                        "config": config.to_dict(),
                        "task": task.to_dict(),
                        "overwrite": bool(overwrite),
                        "physical_gpu": int(gpu),
                    },
                )
                log_path = log_dir / f"{task.ordinal:04d}_{task.scene_id}.log"
                handle = log_path.open("w", encoding="utf-8")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = gpu
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                src = str(Path(__file__).resolve().parents[2])
                env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                command = [
                    sys.executable,
                    "-m",
                    "pipeline",
                    "--_worker-task",
                    str(payload_path),
                ]
                task_started[task.scene_id] = time.perf_counter()
                try:
                    process = subprocess.Popen(
                        command,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        env=env,
                        cwd=str(Path(__file__).resolve().parents[3]),
                    )
                except BaseException:
                    handle.close()
                    _record_task_metrics(
                        output, task, run_manifest, status="launch_failed", exit_code=None,
                        elapsed_seconds=time.perf_counter() - task_started[task.scene_id],
                        run_started_ns=run_started_ns)
                    raise
                active[process] = (gpu, task, handle)
                run_manifest["task_metrics"][task.scene_id]["status"] = "running"
                _json_dump(output / "run_manifest.json", run_manifest)
                print(
                    f"launched scene {task.scene_id} ({task.view_count} views) on physical GPU {gpu}; log={log_path}",
                    flush=True,
                )
            if not active:
                continue
            time.sleep(1.0)
            for process, (gpu, task, handle) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                del active[process]
                free.append(gpu)
                free.sort(key=lambda value: gpu_ids.index(value))
                _record_task_metrics(
                    output, task, run_manifest,
                    status="failed" if code else "prepared" if prepare_only else "complete",
                    exit_code=int(code), elapsed_seconds=time.perf_counter() - task_started[task.scene_id],
                    run_started_ns=run_started_ns)
                if prepare_only:
                    status = "prepared" if code == 0 else "failed"
                    run_manifest.setdefault("preparation_status", {})[task.scene_id] = status
                    _json_dump(output / "run_manifest.json", run_manifest)
                    if code:
                        failures.append(task.scene_id)
                    print(f"scene {task.scene_id} {status} on GPU {gpu}; Codex was not invoked", flush=True)
                    continue
                evaluation_path = output / task.scene_id / "evaluation.json"
                evaluation_result = {
                    "scene_id": task.scene_id, "status": "unavailable",
                    "error": "worker did not produce an evaluation report in this run",
                }
                try:
                    if evaluation_path.stat().st_mtime_ns >= run_started_ns:
                        evaluation_result = json.loads(evaluation_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                summary = {}
                summary_path = output / task.scene_id / "summary.json"
                try:
                    if summary_path.stat().st_mtime_ns >= run_started_ns:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                inference_seconds = None
                candidate = summary.get("inference_seconds")
                if (summary.get("inference_status") == "complete" or summary.get("status") == "complete"):
                    if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                        candidate = float(candidate)
                        if np.isfinite(candidate) and candidate >= 0.0:
                            inference_seconds = candidate
                run_manifest["scene_inference_seconds"][task.scene_id] = inference_seconds
                _json_dump(output / "run_manifest.json", run_manifest)
                if summary:
                    evaluation_result.update(pipeline_status=summary.get("status"), render=summary.get("render"))
                evaluation_result["worker_exit_code"] = int(code)
                evaluation_results[task.scene_id] = evaluation_result
                summarize_evaluations(output, current_scenes=evaluation_results)
                if code != 0:
                    failures.append(task.scene_id)
                    detail = "; inference and evaluation retained" if summary.get("status") == "render_failed" else ""
                    print(f"scene {task.scene_id} failed on GPU {gpu} (exit {code}){detail}", flush=True)
                else:
                    if inference_seconds is None:
                        print(
                            f"scene {task.scene_id} completed on GPU {gpu}; inference time unavailable",
                            flush=True,
                        )
                    else:
                        print(
                            f"scene {task.scene_id} completed on GPU {gpu}; "
                            f"inference_seconds={inference_seconds:.3f}",
                            flush=True,
                        )
    finally:
        for process, (_, task, handle) in active.items():
            process.terminate()
            code = process.wait()
            handle.close()
            _record_task_metrics(
                output, task, run_manifest, status="interrupted", exit_code=code,
                elapsed_seconds=time.perf_counter() - task_started[task.scene_id], run_started_ns=run_started_ns)
        if not prepare_only:
            summarize_evaluations(output, current_scenes=evaluation_results)
    if failures:
        print(f"failed scenes: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0

