"""Apply one fitted scene transform to exported assets before any evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
import shutil
import struct
import time

import numpy as np

from pipeline.evaluation.alignment import fit_scene_alignment
from pipeline.evaluation.metrics import load_evaluation_geometry, _write_json


@dataclass
class AlignedScene:
    records: list
    geometry: tuple | None
    scene_glb: Path
    metadata: dict


def _transform_glb(path, matrix):
    """Wrap GLB scene roots; copy the binary geometry/material chunks verbatim.

    Re-exporting meshes recomputes normals and encodes textures unnecessarily.
    GLB 2.0 has a 12-byte header and a first JSON chunk (8-byte chunk header).
    Buffer offsets are relative to the unchanged BIN chunk, not the file.
    """
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with path.open("rb") as src:
            header = src.read(20)
            if len(header) != 20:
                raise ValueError(f"truncated GLB header: {path}")
            magic, version, size, json_size, chunk_type = struct.unpack("<4sIII4s", header)
            if magic != b"glTF" or version != 2 or chunk_type != b"JSON":
                raise ValueError(f"alignment requires a GLB 2.0 scene: {path}")
            if size != path.stat().st_size or json_size > size - 20 or json_size % 4:
                raise ValueError(f"invalid GLB chunk lengths: {path}")
            tree = json.loads(src.read(json_size))
            nodes = tree.setdefault("nodes", [])
            # trimesh uses a virtual base frame named "world". An existing
            # node with that name below our wrapper would form a graph cycle
            # and silently bypass the wrapper on reload. Names are labels;
            # node indices (including animation/skin references) stay intact.
            for index, node in enumerate(nodes):
                if node.get("name") == "world":
                    node["name"] = f"unaligned_world_{index}"
            if not tree.get("scenes"):
                raise ValueError(f"GLB contains no scenes: {path}")
            for scene in tree["scenes"]:
                children = scene.get("nodes", [])
                if children:
                    scene["nodes"] = [len(nodes)]
                    nodes.append({"name": "shared_scene_alignment", "children": children,
                                  "matrix": np.asarray(matrix).T.reshape(-1).tolist()})
            encoded = json.dumps(tree, separators=(",", ":"), allow_nan=False).encode("utf-8")
            encoded += b" " * (-len(encoded) % 4)
            with temporary.open("wb") as dst:
                dst.write(struct.pack("<4sIII4s", magic, version,
                                      size - json_size + len(encoded), len(encoded), chunk_type))
                dst.write(encoded)
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def align_scene(sample, records, scene_dir, config, *, seed, device=None):
    """Fit on fixed matched foreground IDs, then transform the *entire* scene.

    Replace the scene and object GLBs in place; keep the shared matrix in JSON.
    Returned records, cached geometry and files use the same aligned frame.
    """
    started = time.perf_counter()
    scene_dir = Path(scene_dir)
    report_path = scene_dir / "alignment.json"
    metadata = {"status": "failed", "scene_id": sample.scene_id}
    try:
        predicted, target, identities = load_evaluation_geometry(sample, records)
        loaded = time.perf_counter()
        matrix, fit = fit_scene_alignment(predicted, target, config, seed=seed, device=device)
        metadata.update(fit)
        exporting = time.perf_counter()
        scene_glb = scene_dir / "predicted_scene.glb"
        _transform_glb(scene_glb, matrix)
        aligned_records = []
        for record, mesh in zip(records, predicted):
            path = Path(record["world_glb"])
            _transform_glb(path, matrix)
            aligned = {**record, "scene_alignment": str(report_path)}
            if "object_to_world" in record:
                aligned["unaligned_object_to_world"] = record["object_to_world"]
                aligned["object_to_world"] = (matrix @ np.asarray(record["object_to_world"])).tolist()
            mesh.apply_transform(matrix)
            aligned_records.append(aligned)
        metadata.update(
            status="complete",
            aligned_scene=str(scene_glb),
            fitted_objects=[{"mask_id": i["mask_id"], "object_id": i["object_id"]} for i in identities],
            geometry_loading_seconds=loaded - started,
            export_seconds=time.perf_counter() - exporting,
            elapsed_seconds=time.perf_counter() - started,
        )
        _write_json(report_path, metadata)
        return AlignedScene(aligned_records, (predicted, target, identities), scene_glb,
                            metadata)
    except Exception as exc:
        metadata.update(error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - started)
        _write_json(report_path, metadata)
        raise
