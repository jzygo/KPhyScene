"""Atomic scene-local checkpoints for reconstruction comparisons.

Geometry dependencies and implementation versions identify a cache file;
sampling settings identify individual work units within that file. Method
labels/column positions deliberately do not participate in cache identity.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy
import scipy
import trimesh

SCHEMA_VERSION = 1


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def file_signature(path):
    path = Path(path).expanduser().resolve()
    try:
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    except OSError:
        return [str(path), "missing"]


@lru_cache(maxsize=1)
def implementation_signature():
    source = Path(__file__).resolve().parents[2]
    files = ("pipeline/evaluation/comparison_cache.py", "pipeline/evaluation/compare.py",
             "pipeline/evaluation/metrics.py", "pipeline/evaluation/alignment.py",
             "pipeline/config.py", "multi_view_trellisv2_stage1/geometry.py",
             "multi_view_trellisv2_stage2/coordinates.py",
             "multi_view_trellisv2_common/geometry_contract.py")
    return _digest({"code": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                              for name in files},
                    "python": sys.version, "numpy": numpy.__version__,
                    "scipy": scipy.__version__, "trimesh": trimesh.__version__})


def remap_methods(value, mapping):
    """Only dictionary keys and method_ids contain comparison column IDs."""
    if isinstance(value, list):
        return [remap_methods(item, mapping) for item in value]
    if isinstance(value, dict):
        return {mapping.get(key, key): ([mapping.get(item, item) for item in item_value]
                                      if key == "method_ids" else remap_methods(item_value, mapping))
                for key, item_value in value.items()}
    return value


class SceneComparisonCache:
    def __init__(self, directories, dependencies, selection, *, enabled=True, refresh=False):
        self.enabled = enabled
        self.signature = _digest({"implementation": implementation_signature(),
                                  "inputs": dependencies, "selection": selection}) if enabled else None
        self.paths = [Path(directory) / "_comparison_cache" / f"{self.signature}.json"
                      for directory in directories] if enabled else []
        self.data = {"schema_version": SCHEMA_VERSION, "signature": self.signature,
                     "dependencies": dependencies, "selection": selection, "units": {}}
        self.hits = self.misses = 0
        if enabled and not refresh:
            for path in self.paths:
                try:
                    data = json.loads(path.read_text())
                    if (data.get("schema_version") == SCHEMA_VERSION
                            and data.get("signature") == self.signature
                            and isinstance(data.get("units"), dict)
                            and data.get("checksum") == _digest(data["units"])):
                        self.data = data
                        break
                except (OSError, ValueError, TypeError, AttributeError):
                    continue

    def get(self, key):
        key = json.dumps(key, ensure_ascii=True, separators=(",", ":"))
        if self.enabled and key in self.data["units"]:
            self.hits += 1
            return deepcopy(self.data["units"][key])
        self.misses += 1
        return None

    def put(self, key, value):
        if not self.enabled:
            return
        key = json.dumps(key, ensure_ascii=True, separators=(",", ":"))
        self.data["units"][key] = deepcopy(value)
        self.data["checksum"] = _digest(self.data["units"])
        # Write after every expensive unit, not only after the scene completes.
        for path in self.paths:
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(self.data, ensure_ascii=True, allow_nan=False))
                temporary.replace(path)
            except OSError as exc:
                warnings.warn(f"Cannot write comparison cache {path}: {exc}", RuntimeWarning)
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
