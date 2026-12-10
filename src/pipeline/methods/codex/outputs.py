"""Import mask identities and already placed GLBs only after Codex exits."""
from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import trimesh

from depth_to_translation.data import _normalize_background_registry
from pipeline.artifacts.exporter import add_scene
from pipeline.runtime.io import _json_dump


def import_outputs(source, bundle):
    root = bundle.root
    objects = root / "objects"
    registry = {int(obj["mask_id"]): obj for obj in _normalize_background_registry(source.scene["objects"])
                if not obj["is_background"]}
    allowed = set(bundle.foreground_ids)
    seen = set()
    records = []
    assembled = trimesh.Scene()
    for directory in sorted(objects.iterdir()):
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError("objects/ must contain one real directory per object")
        transform_path = directory / "transform.json"
        glb = directory / "world.glb"
        if not transform_path.is_file() or not glb.is_file():
            raise ValueError(f"missing world.glb or transform.json in {directory.name}")
        # Defend import-only callers as well as the full lifecycle audit.
        for path in directory.rglob("*"):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise ValueError("linked output assets are forbidden")
        metadata = json.loads(transform_path.read_text())
        mask_id = metadata.get("mask_id")
        if type(mask_id) is not int or mask_id not in allowed or mask_id in seen:
            raise ValueError(f"invalid, background or duplicate output mask_id: {mask_id}")
        if metadata.get("world_glb") != "world.glb" or metadata.get("glb_coordinate_system") != "world":
            raise ValueError("Codex must export world.glb in world coordinates")
        matrix = np.asarray(metadata.get("object_to_world"), dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
                or abs(np.linalg.det(matrix[:3, :3])) < 1e-12):
            raise ValueError("object_to_world must be a finite invertible homogeneous 4x4 matrix")
        # GLBs must be self-contained: external buffer/image URIs could otherwise
        # cause the loader to read arbitrary files after inference.
        with glb.open("rb") as handle:
            header = handle.read(20)
            if len(header) != 20:
                raise ValueError("truncated Codex GLB")
            magic, version, size, json_size, kind = struct.unpack("<4sIII4s", header)
            if magic != b"glTF" or version != 2 or kind != b"JSON" or size != glb.stat().st_size or json_size > size - 20:
                raise ValueError("invalid Codex GLB 2.0")
            tree = json.loads(handle.read(json_size))
        for item in (*tree.get("buffers", []), *tree.get("images", [])):
            uri = item.get("uri")
            if uri is not None and not uri.startswith("data:"):
                raise ValueError("Codex GLB must not reference external resources")
        asset = trimesh.load(glb, force="scene", process=False)
        mesh = asset.to_mesh()
        if (not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
                or not np.isfinite(mesh.area) or mesh.area <= 0):
            raise ValueError(f"empty or nonfinite geometry for mask {mask_id}")
        # Preserve all GLB node transforms and materials. JSON is metadata only.
        add_scene(assembled, asset, prefix=f"object_{mask_id:05d}")
        obj = registry[mask_id]
        records.append(dict(mask_id=mask_id, object_id=str(obj["object_id"]), category=obj.get("category"),
                            world_glb=str(glb), object_to_world=matrix.tolist(),
                            transform_json=str(transform_path)))
        seen.add(mask_id)
    if allowed and not records:
        raise ValueError("Codex produced no foreground object assets")
    (root / "predicted_scene.glb").write_bytes(trimesh.exchange.gltf.export_glb(assembled))
    matching = dict(schema="codex_gt_mask_ids_v1", instance_source="gt",
                    visible_foreground_mask_ids=sorted(allowed), matched_count=len(records),
                    matches=[dict(mask_id=r["mask_id"], object_id=r["object_id"]) for r in records],
                    unreconstructed_mask_ids=sorted(allowed - seen))
    _json_dump(root / "matching.json", matching)
    return records, matching


def save_aligned_transforms(records):
    """Keep each transform.json consistent with the in-place aligned world GLB."""
    for record in records:
        path = record.get("transform_json")
        if path is None:
            continue
        path = Path(path)
        metadata = json.loads(path.read_text())
        metadata.update(object_to_world=record["object_to_world"],
                        unaligned_object_to_world=record["unaligned_object_to_world"],
                        scene_alignment=record["scene_alignment"])
        _json_dump(path, metadata)
