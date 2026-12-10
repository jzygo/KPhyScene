"""File locks and atomic artifacts shared with the Isaac Python process."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

import numpy as np


@contextmanager
def locked(path):
    """Lock an artifact without holding its inode across atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _atomic_file(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, mode) as handle:
            yield handle
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_json(path, value):
    with _atomic_file(path, 'w') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)


def atomic_npz(path, **arrays):
    with _atomic_file(path, 'wb') as handle:
        np.savez_compressed(handle, **arrays)
