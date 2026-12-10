"""GPU jobs in a separate mount namespace, retaining observation-only access.

The bundled Codex sandbox hides NVIDIA devices; its read binds are nodev and
its write grants assume directories. A file queue works with networking fully
disabled. Only this trusted parent launches jobs, always inside bubblewrap.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading

from .inputs import PYTHON_ROOT, RESOURCE_ROOTS


CLIENT = '''"""Run a command in the observation-only GPU sandbox; no network needed."""
import json
import os
from pathlib import Path
import sys
import time
import uuid

code = Path(__file__).resolve().parent
queue = code / ".gpu_queue"
argv = sys.argv[1:]
if argv[:1] == ["--"]:
    argv = argv[1:]
if not argv:
    raise SystemExit("Usage: python gpu_exec.py -- /path/to/python code/script.py [args...]")
job = uuid.uuid4().hex
temporary = queue / (job + ".tmp")
temporary.write_text(json.dumps(dict(argv=argv, env=dict(os.environ))))
temporary.replace(queue / (job + ".request.json"))
response = queue / (job + ".response.json")
while not response.exists():
    if not (queue / "active").exists():
        raise SystemExit("GPU executor is not running")
    time.sleep(0.1)
result = json.loads(response.read_text())
print(result.get("stdout", ""), end="")
print(result.get("stderr", ""), end="", file=sys.stderr)
if "logs" in result:
    print("Full GPU job logs: " + ", ".join(result["logs"]), file=sys.stderr)
raise SystemExit(result["returncode"])
'''


def device_paths():
    """Pass driver character devices, never block devices or the whole /dev."""
    paths = list(Path("/dev").glob("nvidia*")) + list(Path("/dev/dri").glob("renderD*"))
    paths += list(Path("/dev/nvidia-caps").glob("nvidia-cap*"))
    return sorted(path for path in paths if not path.is_symlink()
                  and stat.S_ISCHR(path.stat().st_mode) and os.access(path, os.R_OK | os.W_OK))


def gpu_command(root, argv, environment):
    root = Path(root).resolve()
    command = ["/usr/bin/bwrap", "--die-with-parent", "--new-session",
               "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc",
               "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--tmpfs", "/dev/shm"]
    # /sys is hardware metadata; the private /proc exposes only this job's
    # processes. The NVIDIA proc subtree is needed by the driver.
    roots = ("/bin", "/sbin", "/usr", "/lib", "/lib64", "/etc", "/sys",
             "/proc/driver/nvidia", PYTHON_ROOT, *RESOURCE_ROOTS, str(root))
    for value in dict.fromkeys(roots):
        if Path(value).exists():
            command.extend(["--ro-bind", value, value])
            resolved = str(Path(value).resolve())
            if resolved != value:
                command.extend(["--ro-bind", resolved, resolved])
    for path in device_paths():
        command.extend(["--dev-bind", str(path), str(path)])
    for name in ("code", "objects"):
        path = str(root / name)
        command.extend(["--bind", path, path])
    command.extend(["--chdir", str(root), "--clearenv"])
    for key, value in environment.items():
        command.extend(["--setenv", key, value])
    return [*command, "--", *argv]


class GPUExecutor:
    """Serve one GPU job at a time; stop all jobs before evaluation can start."""

    def __init__(self, root, environment, timeout):
        self.root = Path(root).resolve()
        self.environment = dict(environment)
        self.timeout = timeout
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.process = None

    def __enter__(self):
        if not Path("/usr/bin/bwrap").is_file():
            raise RuntimeError("The restricted GPU executor requires /usr/bin/bwrap")
        code = self.root / "code"
        (code / "gpu_exec.py").write_text(CLIENT)
        queue = code / ".gpu_queue"
        queue.mkdir(mode=0o700)
        self.queue_fd = os.open(queue, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.code_fd = os.open(code, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self._write("active", dict(status="active"))
        self.thread = threading.Thread(target=self._serve, name="codex-gpu-executor", daemon=True)
        self.thread.start()
        return self

    def _write(self, name, value):
        temporary = name + ".writing"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=self.queue_fd)
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle)
        os.replace(temporary, name, src_dir_fd=self.queue_fd, dst_dir_fd=self.queue_fd)

    def _serve(self):
        while not self.stop.wait(0.1):
            for name in os.listdir(self.queue_fd):
                if not re.fullmatch(r"[0-9a-f]{32}\.request\.json", name):
                    continue
                job = name[:32]
                try:
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.queue_fd)
                    with os.fdopen(fd) as handle:
                        info = os.fstat(handle.fileno())
                        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
                            raise ValueError("invalid GPU request file")
                        request = json.load(handle)
                    result = self._execute(job, request)
                except Exception as exc:
                    result = dict(returncode=1, stderr=f"GPU executor: {type(exc).__name__}: {exc}\n")
                try:
                    self._write(job + ".response.json", result)
                except FileExistsError:
                    pass
                os.unlink(name, dir_fd=self.queue_fd)
                if self.stop.is_set():
                    return

    def _execute(self, job, request):
        argv, env = request["argv"], request.get("env", {})
        if not isinstance(argv, list) or not argv or any(not isinstance(v, str) or "\0" in v for v in argv):
            raise ValueError("GPU argv must be a nonempty string list")
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                            or "\0" in k + v or "=" in k for k, v in env.items()):
            raise ValueError("GPU env must map valid strings to strings")
        # No host credentials or source PYTHONPATH enter the job. Environment
        # values supplied by the client cannot escape the mount namespace.
        env = {**env, **self.environment}
        logs = [f"gpu_{job}.{stream}.log" for stream in ("stdout", "stderr")]
        handles = []
        try:
            for name in logs:
                fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=self.code_fd)
                handles.append(os.fdopen(fd, "w+b"))
            with self.lock:
                if self.stop.is_set():
                    raise RuntimeError("GPU executor stopped")
                self.process = subprocess.Popen(
                    gpu_command(self.root, argv, env), stdin=subprocess.DEVNULL,
                    stdout=handles[0], stderr=handles[1], start_new_session=True,
                    env={"PATH": "/usr/bin:/bin"})
                process = self.process
            try:
                process.wait(timeout=self.timeout)
            finally:
                self._terminate(process)
                with self.lock:
                    self.process = None
            output = []
            for handle in handles:
                handle.seek(max(0, handle.seek(0, os.SEEK_END) - 32768))
                output.append(handle.read().decode("utf-8", errors="replace"))
            return dict(returncode=process.returncode, stdout=output[0], stderr=output[1],
                        logs=["code/" + name for name in logs])
        finally:
            for handle in handles:
                handle.close()

    @staticmethod
    def _terminate(process):
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()

    def __exit__(self, *exc):
        self.stop.set()
        with self.lock:
            if self.process is not None:
                self._terminate(self.process)
        self.thread.join(timeout=15)
        if self.thread.is_alive():
            raise RuntimeError("GPU executor did not stop; refusing to proceed to evaluation")
        os.unlink("active", dir_fd=self.queue_fd)
        os.close(self.queue_fd)
        os.close(self.code_fd)
