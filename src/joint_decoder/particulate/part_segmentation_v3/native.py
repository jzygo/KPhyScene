"""Build the small CPU-only geometry extension once, under a process lock."""
import fcntl
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sysconfig

_MODULE = None


def native():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    import pybind11
    source = Path(__file__).with_suffix(".cpp")
    fingerprint = hashlib.sha256(source.read_bytes() + sysconfig.get_config_var("SOABI").encode()).hexdigest()[:16]
    directory = source.parent / "temp" / "native" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / ("_part_geometry_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            temporary = output.with_suffix(output.suffix + ".tmp")
            command = ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                       "-I" + pybind11.get_include(), "-I" + sysconfig.get_paths()["include"],
                       str(source), "-o", str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError("geometry extension build failed:\n" + result.stderr)
            temporary.replace(output)
    spec = importlib.util.spec_from_file_location("_part_geometry_native", output)
    _MODULE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_MODULE)
    return _MODULE
