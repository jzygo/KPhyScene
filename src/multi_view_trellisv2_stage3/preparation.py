"""Bounded, ordered preparation on GPUs separate from the training ranks.

The run directory contains only requests, acknowledgements and failure state.
Tensor payloads are temporary transport files removed by the consumer. A worker
owns one set of frozen models and can serve several logical training ranks.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

import torch

from .config import config_from_dict, load_config, parse_gpu_ids, requires_blender_rgb, resolve_paths
from .model import RawStage3Batch
from .prepared_data import BatchPreparer, PreparedBatch


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".write-", delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False)
            out.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _job_name(step: int, rank: int) -> str:
    return f"{int(step):012d}-{int(rank):06d}.json"


def _failure(session: Path, message: str) -> None:
    # Each writer publishes a complete diagnostic. Consumers never read a
    # partial traceback, including when two workers fail at the same time.
    _atomic_json(session / "failure.json", {"message": message})


def _check_failure(session: Path) -> None:
    failure = session / "failure.json"
    if failure.exists():
        raise RuntimeError("Stage3 preparation failed:\n" + json.loads(failure.read_text())["message"])
    if (session / "STOP").exists():
        raise RuntimeError("Stage3 preparation stopped before the requested batch was ready")


class PreparationPool:
    """Single owner (rank zero) of one subprocess per physical prepare GPU."""

    def __init__(self, config, gpu_ids: list[str]) -> None:
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("preparation requires a nonempty, unique GPU pool")
        self.config, self.gpu_ids = config, list(gpu_ids)
        self.session: Path | None = None
        self.processes: list[subprocess.Popen] = []
        self._logs: list[Any] = []
        self._stopping = threading.Event()
        self._monitor: threading.Thread | None = None

    def _command(self, worker: int) -> list[str]:
        return [sys.executable, "-u", "-m", "multi_view_trellisv2_stage3.preparation", "--worker-session", str(self.session),
                "--worker-id", str(worker)]

    def start(self) -> str:
        if self.session is not None:
            raise RuntimeError("preparation pool has already started")
        root = Path(self.config.preparation.temporary_dir or Path(self.config.paths.output_dir) / "cache_temp")
        root.mkdir(parents=True, exist_ok=True)
        self.session = Path(tempfile.mkdtemp(prefix="run-", dir=root))
        for name in ("requests", "working", "ready", "batches"):
            (self.session / name).mkdir()
        runtime_config = deepcopy(self.config)
        runtime_config.preparation.keep_cache = False
        runtime_config.preparation.cache_dir = str(self.session / "batches")
        runtime_config.preparation.temporary_dir = str(self.session / "workspaces")
        _atomic_json(self.session / "config.json", runtime_config.to_dict())
        _atomic_json(self.session / "owner.json", {"pid": os.getpid()})
        try:
            for worker, gpu in enumerate(self.gpu_ids):
                environment = dict(os.environ)
                # These processes are independent producers, never DDP ranks.
                for key in list(environment):
                    if key in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                               "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"} or key.startswith("TORCHELASTIC_"):
                        environment.pop(key, None)
                environment.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                                   OMP_NUM_THREADS=str(self.config.preparation.worker_threads),
                                   MKL_NUM_THREADS=str(self.config.preparation.worker_threads))
                log = (self.session / f"worker-{worker}.log").open("ab", buffering=0)
                self._logs.append(log)
                self.processes.append(subprocess.Popen(
                    self._command(worker), env=environment, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                ))
            self._monitor = threading.Thread(target=self._watch, name="stage3-prepare-watch", daemon=True)
            self._monitor.start()
        except BaseException:
            self.close()
            raise
        return str(self.session)

    def _watch(self) -> None:
        # A rank may already be blocked in backward when a different rank's
        # producer dies. Independent monitoring lets that waiting consumer
        # raise, so torchrun can stop all ranks rather than await NCCL timeout.
        while not self._stopping.wait(.2):
            for worker, process in enumerate(self.processes):
                code = process.poll()
                if code is not None:
                    if self.session is not None and not (self.session / "failure.json").exists():
                        log = self.session / f"worker-{worker}.log"
                        try:
                            with log.open("rb") as handle:
                                handle.seek(max(0, log.stat().st_size - 8000))
                                tail = handle.read().decode(errors="replace")
                        except OSError as exc:
                            tail = f"could not read worker log: {exc}"
                        _failure(self.session, f"worker {worker} exited with status {code}; log: {log}\n{tail}")
                    return

    def close(self) -> None:
        self._stopping.set()
        if self.session is not None:
            (self.session / "STOP").touch()
        if self._monitor is not None:
            self._monitor.join(timeout=2)
        # Also stop a worker's current Blender child. Killing only Python
        # leaves a renderer holding the shared GPU lock after training exits.
        for process in self.processes:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            # The leader can exit before a Blender descendant (or after a
            # crash). Clean the entire owned group even when poll() was done.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        for log in self._logs:
            log.close()
        if self.session is not None:
            shutil.rmtree(self.session / "batches", ignore_errors=True)
            shutil.rmtree(self.session / "workspaces", ignore_errors=True)
        # Retain small logs/failure records for diagnosis; no tensor payloads.
        if self.session is not None:
            for directory in ("requests", "working", "ready"):
                shutil.rmtree(self.session / directory, ignore_errors=True)


class BatchPreparationError(RuntimeError):
    """A failed batch that can be skipped without stopping preparation."""


class PreparedBatchSource:
    """Ordered consumer with a bounded lookahead, or equivalent inline mode."""

    def __init__(self, config, *, rank: int, device, start_step: int, max_steps: int,
                 session_dir: str | None = None) -> None:
        self.config, self.rank, self.device = config, int(rank), device
        self.next_step, self.max_steps = int(start_step), int(max_steps)
        self.session = Path(session_dir) if session_dir is not None else None
        self.preparer: BatchPreparer | None = None
        self.pending: set[int] = set()
        self._closed = False

    def __enter__(self):
        self._fill()
        return self

    def __exit__(self, *_):
        self.close()

    def _fill(self) -> None:
        if self.session is None or self._closed:
            return
        for step in range(self.next_step, min(self.max_steps, self.next_step + self.config.preparation.prefetch_steps)):
            if step not in self.pending:
                _atomic_json(self.session / "requests" / _job_name(step, self.rank),
                             {"step": step, "rank": self.rank})
                self.pending.add(step)

    def get(self, step: int) -> PreparedBatch:
        if self._closed:
            raise RuntimeError("prepared batch source is closed")
        if int(step) != self.next_step or step >= self.max_steps:
            raise ValueError(f"expected preparation step {self.next_step}, got {step}")
        try:
            return self._get(step)
        except Exception as exc:
            if self.session is not None and (self.session / "failure.json").exists():
                raise  # A dead worker pool cannot prepare subsequent steps.
            raise BatchPreparationError(str(exc)) from exc
        finally:
            self.pending.discard(step)
            self.next_step += 1
            self._fill()

    def _get(self, step: int) -> PreparedBatch:
        started = time.monotonic()
        hit = False
        if self.session is None:
            if self.preparer is None:
                self.preparer = BatchPreparer(self.config, device=self.device)
            batch = self.preparer.prepare(step, self.rank)
        else:
            self._fill()
            ready = self.session / "ready" / _job_name(step, self.rank)
            while not ready.exists():
                _check_failure(self.session)
                if time.monotonic() - started > self.config.preparation.timeout_seconds:
                    message = f"timed out waiting for step {step}, rank {self.rank}; preparation logs: {self.session}"
                    _failure(self.session, message)
                    raise TimeoutError(message)
                time.sleep(.05)
            _check_failure(self.session)
            response = json.loads(ready.read_text())
            if "error" in response:
                ready.unlink(missing_ok=True)
                raise BatchPreparationError(response["error"])
            payload_path = self.session / "batches" / ready.with_suffix(".pt").name
            try:
                payload = torch.load(payload_path, map_location="cpu", weights_only=True)
                batch = PreparedBatch(RawStage3Batch(**payload["raw"]), payload["metrics"])
            finally:
                payload_path.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)
            self.pending.discard(step)
        # Copy so repeated loads never carry stale consumer timings.
        batch.metrics = dict(batch.metrics, prepared_cache_hit=hit,
                             prepare_wait_seconds=time.monotonic() - started)
        return batch

    def close(self) -> None:
        self._closed = True
        if self.preparer is not None:
            self.preparer.close()
        self.preparer = None


def run_worker(session_dir: str | Path, worker: int, *, device="cuda:0", preparer_factory=BatchPreparer) -> None:
    """Claim the oldest requested step; physical worker IDs never seed data."""
    session = Path(session_dir)
    config = config_from_dict(json.loads((session / "config.json").read_text()))
    current: dict[str, Any] | None = None
    preparer = None
    try:
        while not (session / "STOP").exists():
            if (session / "failure.json").exists():
                _check_failure(session)
            claimed = None
            # Zero-padded step comes before rank: no rank can enqueue an
            # entire epoch ahead of the other ranks' current step.
            for path in sorted((session / "requests").glob("*.json")):
                destination = session / "working" / path.name
                try:
                    os.rename(path, destination)
                except FileNotFoundError:
                    continue
                claimed = destination
                break
            if claimed is None:
                time.sleep(.05)
                continue
            current = json.loads(claimed.read_text())
            step, rank = int(current["step"]), int(current["rank"])
            response = {"step": step, "rank": rank}
            try:
                if preparer is None:
                    preparer = preparer_factory(config, device=device)
                batch = preparer.prepare(step, rank)
                path = session / "batches" / claimed.with_suffix(".pt").name
                temporary = path.with_suffix(f".{worker}.tmp")
                try:
                    torch.save({"raw": vars(batch.raw), "metrics": batch.metrics}, temporary)
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
                response["cache_hit"] = False
            except Exception:
                response["error"] = traceback.format_exc()
            _atomic_json(session / "ready" / claimed.name, response)
            claimed.unlink(missing_ok=True)
            current = None
    except BaseException:
        _failure(session, f"worker {worker}, job {current}:\n{traceback.format_exc()}")
        raise
    finally:
        if preparer is not None:
            preparer.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-session", help=argparse.SUPPRESS)
    parser.add_argument("--worker-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--gpus", help="physical preparation GPUs")
    parser.add_argument("--render-gpus", help="physical Blender GPUs, disjoint from preparation GPUs")
    parser.add_argument("--world-size", type=int, default=1, help="logical training ranks to prepare")
    parser.add_argument("--start-step", type=int, default=0, help="zero-based training step")
    parser.add_argument("--steps", type=int, default=1, help="number of steps per logical rank to cache")
    args = parser.parse_args(argv)
    if args.worker_session:
        import torch
        config = config_from_dict(json.loads((Path(args.worker_session) / "config.json").read_text()))
        torch.set_num_threads(config.preparation.worker_threads)
        from multi_view_trellisv2_stage2.trellis import configure_sparse_backends
        configure_sparse_backends(config)
        owner = json.loads((Path(args.worker_session) / "owner.json").read_text())["pid"]
        def watch_owner():
            while True:
                time.sleep(1)
                try:
                    os.kill(owner, 0)
                except ProcessLookupError:
                    # Popen made this worker a session/group leader. Include
                    # any Blender child if torchrun killed the owning rank.
                    os.killpg(os.getpgrp(), signal.SIGKILL)
                    return
        threading.Thread(target=watch_owner, name="stage3-prepare-owner", daemon=True).start()
        run_worker(args.worker_session, args.worker_id)
        return
    config = resolve_paths(load_config(args.config))
    devices = parse_gpu_ids(args.gpus or config.preparation.gpu_devices or "")
    rendering = args.render_gpus or config.render.gpu_devices
    if requires_blender_rgb(config):
        if rendering is None:
            parser.error("specify --render-gpus or render.gpu_devices")
        if str(rendering).lower() != "cpu" and set(devices).intersection(parse_gpu_ids(rendering)):
            parser.error("preparation and rendering GPUs must be disjoint")
    if args.world_size < 1 or args.start_step < 0 or args.steps < 1:
        parser.error("world-size/steps must be positive and start-step nonnegative")
    config.render.gpu_devices = rendering
    config.preparation.gpu_devices = ",".join(devices)
    config.preparation.keep_cache = False
    pool = PreparationPool(config, devices)
    sources = []
    try:
        session = pool.start()
        for rank in range(args.world_size):
            source = PreparedBatchSource(config, rank=rank, device="cpu", start_step=args.start_step,
                                         max_steps=args.start_step + args.steps, session_dir=session)
            sources.append(source)
            source.__enter__()
        for step in range(args.start_step, args.start_step + args.steps):
            for source in sources:
                batch = source.get(step)
                print(json.dumps({"step": step, "rank": source.rank, "scene_id": batch.metrics["scene_id"],
                                  "object_id": batch.metrics["object_id"],
                                  "prepared_cache_hit": batch.metrics["prepared_cache_hit"]}), flush=True)
    finally:
        for source in sources:
            source.close()
        pool.close()


if __name__ == "__main__":
    main()
