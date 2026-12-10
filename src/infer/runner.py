"""Resumable stage processes over one shared complete reconstruction."""

import os
import subprocess
import time
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .config import Config
from .io import file_identity, read_json, signature, write_json

STAGES = ("reconstruct", "joints", "ground-truth", "physics", "visualize")


def postprocess_stages(config, *, reference):
    stages = []
    if config.infer_joints:
        stages.append("joints")
        if reference:
            stages.append("ground-truth")
    if config.optimize_physics:
        stages.append("physics")
    return (*stages, "visualize")


def required_paths(config, stages):
    """Check only the runtimes and checkpoints used by the requested stages."""
    paths = {
        "reconstruct": [config.python, config.dtt, config.stage1, config.stage2]
        + ([] if config.no_mat else [config.stage3]),
        "joints": [config.python, *config.joint_files()],
        "ground-truth": [config.python],
        "physics": [config.physics_python, config.isaac_python, config.relations],
        "visualize": [config.python, config.blender],
    }
    return list(dict.fromkeys(p for stage in stages for p in paths[stage]))


def check_paths(config, stages):
    for path in required_paths(config, stages):
        if not Path(path).is_file():
            raise FileNotFoundError(path)


def worker(payload_path, stage, gpu):
    """Persist actual stage latency, including imports, loading and artifact I/O."""
    import resource

    payload = read_json(payload_path)
    root = Path(payload["scene_dir"]) / "artifacts/performance"
    started = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    success = False
    try:
        result = _worker(payload_path, stage, gpu)
        success = True
        return result
    finally:
        after = resource.getrusage(resource.RUSAGE_SELF)
        child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        record = dict(
            stage=stage, success=success, seconds=time.perf_counter() - started,
            cpu_seconds=(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
                         + child_after.ru_utime + child_after.ru_stime
                         - child_before.ru_utime - child_before.ru_stime),
            max_rss_kib=after.ru_maxrss,
            max_child_rss_kib=child_after.ru_maxrss,
            read_bytes=(after.ru_inblock - before.ru_inblock
                        + child_after.ru_inblock - child_before.ru_inblock) * 512,
            written_bytes=(after.ru_oublock - before.ru_oublock
                           + child_after.ru_oublock - child_before.ru_oublock) * 512,
            resource_scope="worker and waited child processes; RSS peaks reported separately",
        )
        if stage in {"reconstruct", "joints"}:
            import sys

            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                record["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(root / f"{stage}.json", record)
        print(f"PERFORMANCE {stage}: {record['seconds']:.3f}s", flush=True)


def _worker(payload_path, stage, gpu):
    payload = read_json(payload_path)
    config = Config(**payload["config"])
    scene_dir = Path(payload["scene_dir"])
    if stage == "physics":
        from .physics import run

        return run(config, scene_dir, gpu)
    if stage == "visualize":
        from .visualization.prepare import run

        return run(config, scene_dir, gpu)
    if stage == "ground-truth":
        from .ground_truth import run

        return run(
            read_json(scene_dir / "artifacts/reconstruction/summary.json"), scene_dir
        )
    import random

    import numpy as np
    import torch

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for reconstruction/joint inference")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(config.seed)
    torch.set_num_threads(4)
    if stage == "reconstruct":
        from pipeline.contracts import SceneTask

        from .reconstruction import run

        return run(config, SceneTask(**payload["task"]), scene_dir, device)
    from .joints import run

    return run(
        config,
        read_json(scene_dir / "artifacts/reconstruction/summary.json"),
        scene_dir,
        device,
    )


def execute_stage(config, identity, scene_dir, stage, gpu):
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parent.parent)
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=os.pathsep.join(filter(None, (src, f"{src}/physics_optimization", env.get("PYTHONPATH")))),
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    python = config.physics_python if stage == "physics" else config.python
    command = [python, "-m", "infer", "worker", "--payload", str(identity),
               "--stage", stage, "--gpu", str(gpu)]
    log = scene_dir / "artifacts/logs" / f"{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w") as stream:
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    return process.returncode, time.perf_counter() - started, log


def run(config, tasks, gpu=7, dry_run=False, *, gpus=None):
    """Run independent scenes concurrently, with at most one scene on each GPU."""
    gpus = [gpu] if gpus is None else list(gpus)
    if not gpus or any(type(g) is not int or g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("GPU IDs must be unique nonnegative integers; specify at least one")
    rows = []
    seen = set()
    for task in tasks:
        key = task.scene_id
        if key in seen or Path(key).name != key or not key.startswith(("art__", "gen__")):
            raise ValueError(f"Invalid or duplicate test scene ID: {key}")
        seen.add(key)
        rows.append({"task": task.to_dict(), "scene_id": key,
                     "subset": "art" if key.startswith("art__") else "process"})
    stages = ("reconstruct", *postprocess_stages(config, reference=True))
    if dry_run:
        for row in rows:
            print(
                f"{row['subset']}/{row['scene_id']}: up to {row['task']['view_count']} views "
                f"-> {Path(config.output) / row['subset'] / row['scene_id']} (GPUs: {','.join(map(str, gpus))})"
            )
        print(f"{len(rows)} test scenes; stages: {', '.join(stages)}")
        return 0
    check_paths(config, stages)
    checkpoints = [config.dtt, config.stage1, config.stage2]
    if not config.no_mat:
        checkpoints.append(config.stage3)
    if config.infer_joints:
        checkpoints.extend(config.joint_files())
    if config.optimize_physics:
        checkpoints.append(config.relations)
    checkpoints = {path: file_identity(path) for path in checkpoints}
    results = {}

    def record(index, state):
        # Only the coordinator publishes the shared status file. Scene workers
        # write exclusively inside their own scene directory.
        results[index] = state
        write_json(Path(config.output) / "run_status.json", [results[i] for i in sorted(results)])

    if len(gpus) == 1:
        for index, row in enumerate(rows):
            state = _run_scene(config, row, gpus[0], stages, checkpoints)
            record(index, state)
            if state["status"] == "failed":
                return 1
        return 0

    pending = iter(enumerate(rows))
    failed = False
    error = None
    with ThreadPoolExecutor(max_workers=min(len(gpus), len(rows) or 1)) as pool:
        active = {}

        def dispatch(gpu):
            item = next(pending, None)
            if item is not None:
                index, row = item
                active[pool.submit(_run_scene, config, row, gpu, stages, checkpoints)] = (index, gpu)

        for gpu in gpus:
            dispatch(gpu)
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            available = []
            for future in done:
                index, gpu = active.pop(future)
                available.append(gpu)
                try:
                    state = future.result()
                except Exception as exc:
                    # Drain already running scenes, preserving their results,
                    # then propagate the original error without launching more.
                    failed = True
                    if error is None:
                        error = exc
                else:
                    record(index, state)
                    failed = failed or state["status"] == "failed"
            if not failed:
                for gpu in available:
                    dispatch(gpu)
    if error is not None:
        raise error
    return int(failed)


def _run_scene(config, row, gpu, stages, checkpoints):
    """Keep each scene's ordered stages, resume state and cleanup on one GPU."""
    dest = Path(config.output) / row["subset"] / row["scene_id"]
    dest.mkdir(parents=True, exist_ok=True)
    work = dest / "artifacts"
    work.mkdir(exist_ok=True)
    payload = {
        "config": config.to_dict(),
        **row,
        "scene_dir": str(dest.resolve()),
        "checkpoints": checkpoints,
    }
    contract = signature(
        {"config": config.to_dict(), "selection": row, "checkpoints": checkpoints}
    )
    identity = work / "run.json"
    if identity.exists() and read_json(identity).get("signature") != contract:
        raise ValueError(
            f"{dest}: inputs/configuration changed; choose a separate --output to preserve this run"
        )
    write_json(identity, dict(signature=contract, **payload))
    progress = work / "status.json"
    state = (
        read_json(progress)
        if progress.exists()
        else {"scene_id": row["scene_id"], "completed_stages": []}
    )
    from .lifecycle import after_stage, finalize

    cleanup_path = work / "cleanup.json"
    cleanup = read_json(cleanup_path) if cleanup_path.exists() else {}
    if cleanup.get("complete") or cleanup.get("finalizing"):
        from .validation import validate_scene

        validate_scene(config, dest)
        if not cleanup.get("complete"):
            finalize(config, row, dest)
        state.update(status="complete", stage=None)
        write_json(progress, state)
        print(
            f"SKIP {row['scene_id']}: verified final results, assets already released",
            flush=True,
        )
        return state
    failed = False
    for stage in stages:
        if stage in state["completed_stages"]:
            after_stage(dest, stage)
            print(f"SKIP {row['scene_id']} {stage}: already complete", flush=True)
            continue
        state.update(status="running", stage=stage, gpu=gpu, updated=time.time())
        state.pop("exit_code", None)
        state.pop("log", None)
        write_json(progress, state)
        print(f"START {row['scene_id']} {stage} GPU {gpu}", flush=True)
        code, seconds, log = execute_stage(config, identity, dest, stage, gpu)
        state.setdefault("stage_seconds", {})[stage] = seconds
        if code:
            state.update(status="failed", exit_code=code, log=str(log))
            write_json(progress, state)
            print(f"FAILED {row['scene_id']} {stage}: {log}", flush=True)
            failed = True
            break
        if stage not in state["completed_stages"]:
            state["completed_stages"].append(stage)
        write_json(progress, state)
        after_stage(dest, stage)
        print(f"DONE {row['scene_id']} {stage} GPU {gpu}", flush=True)
    if not failed:
        finalize(config, row, dest)
        state.update(status="complete", stage=None)
        write_json(progress, state)
    return state
