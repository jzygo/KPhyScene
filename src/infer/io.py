"""Atomic artifacts and content identities for resumable scene stages."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    from pipeline.runtime.io import _json_dump

    _json_dump(Path(path), jsonable(value))


def read_json(path):
    return json.loads(Path(path).read_text())


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def signature(value):
    return hashlib.sha256(
        json.dumps(jsonable(value), sort_keys=True).encode()
    ).hexdigest()


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    # Transient million-triangle meshes benefit from fast, lossless DEFLATE.
    # Keep standard NPZ members and atomic publication for restart safety.
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in arrays.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(value), allow_pickle=False)
    tmp.replace(path)
