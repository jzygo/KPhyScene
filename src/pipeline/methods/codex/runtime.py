"""Isolated, synchronous Codex invocation; no inherited project instructions."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import time

from .inputs import PYTHON_ROOT, RESOURCE_ROOTS, audit_bundle
from .usage import read_token_usage
from pipeline.runtime.io import _json_dump


def _toml(value):
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(k)}={_toml(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_toml(v) for v in value) + "]"
    return json.dumps(value)


def configuration(root, binary=None):
    """Deny unrelated filesystem reads, not just writes; runtimes are read-only.

    Never use legacy --sandbox here: it overrides the restricted-read profile.
    An unsupported sandbox must fail rather than retry with full access.
    """
    root = Path(root).absolute()
    filesystem = {":root": "deny", ":minimal": "read", str(root): "read",
                  str(root / "code"): "write", str(root / "objects"): "write"}
    for resource in (*RESOURCE_ROOTS, PYTHON_ROOT):
        filesystem[resource] = "read"
        filesystem[str(Path(resource).resolve())] = "read"
    # The sandbox re-execs these helpers inside its mount namespace. Grant the
    # executable files themselves, never their containing user/project tree.
    if binary is None:
        from pipeline.config import CodexConfig
        binary = CodexConfig().binary
    executable = Path(binary).resolve()
    for helper in (executable, executable.with_name("codex-code-mode-host")):
        filesystem[str(helper)] = "read"
    environment = dict(
        PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PIP_NO_INDEX="1",
        TMPDIR=str(root / "code/tmp"), XDG_CACHE_HOME=str(root / "code/cache"),
        HF_HOME=str(root / "code/cache/huggingface"),
        TORCH_HOME=str(root / "code/cache/torch"),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        if key in os.environ:
            environment[key] = os.environ[key]
    return {
        "approval_policy": "never", "default_permissions": "reconstruction",
        "permissions.reconstruction.filesystem": filesystem,
        "permissions.reconstruction.network.enabled": False,
        "features.use_legacy_landlock": False,
        "features.apps": False, "features.multi_agent": False, "features.multi_agent_v2": False,
        "web_search": "disabled", "project_doc_max_bytes": 0,
        "shell_environment_policy.inherit": "none",
        "shell_environment_policy.set": environment,
    }


def build_command(config, root):
    root = Path(root).absolute()
    command = [config.binary, "exec", "--ignore-user-config", "--ignore-rules",
               "--ephemeral", "--skip-git-repo-check", "--cd", str(root),
               "--model", config.model, "--config", f'model_reasoning_effort="{config.reasoning_effort}"',
               "--color", "never", "--json", "--output-last-message", str(root / "code/answer.txt")]
    for key, value in configuration(root, config.binary).items():
        command.extend(["--config", f"{key}={_toml(value)}"])
    command.append("-")
    return command


def invoke_codex(config, bundle):
    audit_bundle(bundle)
    root = bundle.root
    command = build_command(config, root)
    for path in (root / "code/tmp", root / "code/cache"):
        path.mkdir()
    # No job/config file containing source paths is ever passed to this process.
    # Filter parent environment too, independently of the tool-shell policy.
    allowed_env = {"HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "CODEX_HOME",
                   "OPENAI_API_KEY", "CODEX_API_KEY", "SSL_CERT_FILE", "SSL_CERT_DIR",
                   "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "CUDA_VISIBLE_DEVICES",
                   "CUDA_DEVICE_ORDER"}
    env = {key: value for key, value in os.environ.items() if key in allowed_env}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    # From here until wait() completes, the only new files belong to code/objects.
    from .gpu import GPUExecutor
    gpu_environment = configuration(root, config.binary)["shell_environment_policy.set"]
    started = time.perf_counter()
    invocation = dict(status="failed", model=config.model, reasoning_effort=config.reasoning_effort,
                      started_at_utc=datetime.now(timezone.utc).isoformat(),
                      answer="code/answer.txt", events="code/events.jsonl", usage="code/usage.json")
    process = None
    try:
        with GPUExecutor(root, gpu_environment, config.timeout_seconds), \
                (root / "code/events.jsonl").open("w") as events, (root / "code/stderr.log").open("w") as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=events, stderr=errors,
                                       text=True, cwd=root, env=env, start_new_session=True)
            try:
                process.communicate(prompt, timeout=config.timeout_seconds)
            finally:
                # Also stop background helpers before usage or evaluation writes.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        if process.returncode:
            raise RuntimeError(f"Codex exited with status {process.returncode}; see {root / 'code/stderr.log'}")
        if not (root / "code/answer.txt").is_file():
            raise RuntimeError("Codex did not save its final answer")
        audit_bundle(bundle, after_inference=True)
        invocation["status"] = "complete"
        return invocation
    except BaseException as exc:
        invocation.update(status=("timed_out" if isinstance(exc, subprocess.TimeoutExpired) else
                                  "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"),
                          error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        invocation.update(exit_code=process.returncode if process else None,
                          finished_at_utc=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.perf_counter() - started,
                          timing_scope="Codex subprocess and GPU executor startup/shutdown; excludes preparation/evaluation/rendering",
                          token_usage=read_token_usage(root / "code/events.jsonl"))
        # This survives missing/invalid object outputs, failures and timeouts.
        _json_dump(root / "code/usage.json", invocation)
