"""Small reusable torchrun, precision and atomic checkpoint helpers."""
from __future__ import annotations
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import random
import subprocess
import sys
import numpy as np
import torch


def maybe_launch_ddp(module, argv, gpus, child=False):
    ids = [] if not gpus else [x.strip() for x in gpus.split(",") if x.strip()]
    if "RANK" in os.environ or child:
        return
    if len(ids) <= 1:
        if ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids))
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(len(ids)),
        "-m",
        module,
        *argv,
        "--_ddp-child",
    ]
    raise SystemExit(subprocess.run(command, env=env, check=False).returncode)


def distributed_device(requested="auto", timeout_seconds=7200):
    use_cuda = torch.cuda.is_available() and requested != "cpu"
    rank, local, world = (
        int(os.environ.get(k, d))
        for k, d in [("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1")]
    )
    device = torch.device("cuda", local) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if "RANK" in os.environ:
        torch.distributed.init_process_group(
            "nccl" if use_cuda else "gloo", timeout=timedelta(seconds=timeout_seconds)
        )
    group = (
        torch.distributed.new_group(
            backend="gloo", timeout=timedelta(seconds=timeout_seconds)
        )
        if world > 1
        else None
    )
    return rank, world, device, group


def autocast_context(device, precision):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    return (
        torch.autocast("cuda", dtype=dtype)
        if device.type == "cuda" and dtype
        else nullcontext()
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)
