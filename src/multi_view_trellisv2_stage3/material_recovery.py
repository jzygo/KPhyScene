"""Temporary GLB materials shared by stage3 RGB rendering and PBR targets.

Only JSON and new image payloads change: the original geometry BIN is copied
verbatim. Source MTL values are author annotations, not measured materials.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import struct
import tempfile

import numpy as np
from PIL import Image

from multi_view_trellisv2_common.material_contract import semantic_pbr_values


MATERIAL_RECOVERY_POLICY = "source_mtl_opaque_pbr_v1"
FALLBACK_POLICY = "semantic_nonmetal_v1"
_LEGACY_ROUGHNESS = (2.0 / 3.0) ** 0.25


@dataclass(frozen=True)
class CachedAsset:
    path: str
    key: str
    eligible: bool
    provenance: str
    reasons: tuple[str, ...] = ()
    original_path: str = ""
    policy: str = MATERIAL_RECOVERY_POLICY


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _stat(path: Path) -> dict:
    s = path.stat()
    return {"path": str(path.resolve()), "size": s.st_size,
            "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}


def _read_glb(path: Path) -> tuple[dict, int, int]:
    with path.open("rb") as stream:
        magic, version, _ = struct.unpack("<III", stream.read(12))
        if magic != 0x46546C67 or version != 2:
            raise ValueError(f"expected a glTF 2 GLB: {path}")
        length, kind = struct.unpack("<II", stream.read(8))
        if kind != 0x4E4F534A:
            raise ValueError(f"missing GLB JSON chunk: {path}")
        document = json.loads(stream.read(length))
        binary_length, binary_kind = struct.unpack("<II", stream.read(8))
        if binary_kind != 0x004E4942 or len(document["buffers"]) != 1:
            raise ValueError(f"expected one embedded GLB buffer: {path}")
        return document, stream.tell(), binary_length


def _read_mtl(path: Path) -> tuple[dict, str]:
    text = path.read_text()
    materials = {}
    current = None
    for line in text.splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        key, values = fields[0], fields[1:]
        if key == "newmtl":
            current = materials.setdefault(" ".join(values), {})
        elif current is not None:
            if key in {"Pm", "Pr", "d", "Tr", "illum"}:
                current[key] = float(values[0])
            elif key == "map_Pr":
                if values[0].startswith("-"):
                    raise ValueError(f"map_Pr options need an explicit UV/channel conversion: {path}")
                current[key] = " ".join(values)
    return materials, hashlib.sha256(text.encode()).hexdigest()


def _opaque_material(material: dict) -> tuple[dict, list[str], bool]:
    result = deepcopy(material)
    reasons = []
    transparent = result.get("alphaMode", "OPAQUE") != "OPAQUE"
    extensions = result.pop("extensions", {})
    transmission = extensions.get("KHR_materials_transmission", {})
    transparent |= float(transmission.get("transmissionFactor", 0)) > 0
    if transparent:
        reasons.append("unsupported_transparency")
    removed = [name for name in ("normalTexture", "occlusionTexture", "emissiveTexture")
               if result.pop(name, None) is not None]
    if any(result.pop("emissiveFactor", (0, 0, 0))):
        removed.append("emissiveFactor")
    if removed or extensions:
        reasons.append("omitted_non_six_channel_shading")
    result["alphaMode"] = "OPAQUE"
    result.pop("alphaCutoff", None)
    pbr = result.setdefault("pbrMetallicRoughness", {})
    factor = list(pbr.get("baseColorFactor", (1, 1, 1, 1)))
    factor[3] = 1.0
    pbr["baseColorFactor"] = factor
    return result, reasons, not transparent


def _fallback(pbr: dict, category: str) -> tuple[float, float]:
    rough, metal = semantic_pbr_values(category, 0.62, 0.0)
    metal = float(pbr.get("metallicFactor", metal))
    value = pbr.get("roughnessFactor")
    if value is not None and not math.isclose(float(value), _LEGACY_ROUGHNESS, abs_tol=1e-7):
        rough = float(value)
    return rough, metal


def _roughness_png(path: Path) -> bytes:
    with Image.open(path) as image:
        values = np.asarray(image.convert("RGB"))
    if not (np.array_equal(values[..., 0], values[..., 1])
            and np.array_equal(values[..., 0], values[..., 2])):
        raise ValueError(f"map_Pr must be a scalar grayscale data map: {path}")
    packed = np.full_like(values, 255)
    packed[..., 1] = values[..., 0]
    output = io.BytesIO()
    # PNG compression changes storage only; decoded PBR bytes and existing
    # material cache identities remain unchanged.
    Image.fromarray(packed).save(output, format="PNG", compress_level=1)
    return output.getvalue()


def _write_glb(path: Path, document: dict, source: Path, binary_offset: int,
               binary_length: int, payloads: list[bytes]) -> None:
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    total_binary = binary_length + sum(len(payload) for payload in payloads)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            target.write(struct.pack("<III", 0x46546C67, 2, 28 + len(header) + total_binary))
            target.write(struct.pack("<II", len(header), 0x4E4F534A))
            target.write(header)
            target.write(struct.pack("<II", total_binary, 0x004E4942))
            with source.open("rb") as original:
                original.seek(binary_offset)
                remaining = binary_length
                while remaining:
                    block = original.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        raise ValueError(f"truncated GLB BIN: {source}")
                    target.write(block)
                    remaining -= len(block)
            for payload in payloads:
                target.write(payload)
            target.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class MaterialAssetCache:
    def __init__(self, cache_dir: str | Path, fallback_policy: str = FALLBACK_POLICY,
                 *, workers: int = 1):
        if fallback_policy != FALLBACK_POLICY:
            raise ValueError(f"unknown fallback material policy: {fallback_policy}")
        self.root = Path(cache_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.fallback_policy = fallback_policy
        self.workers = max(1, int(workers))

    def prepare(self, record: dict) -> CachedAsset:
        model = record["model"]
        if model.get("source_format") == "art_npz":
            return self._prepare_art(record)
        original = Path((record.get("material_recovery") or {}).get("original_path") or model["path"]).expanduser().resolve()
        document, binary_offset, binary_length = _read_glb(original)
        source = Path(model.get("source_path", original)).expanduser().resolve()
        mtl_path = source.with_suffix(".mtl")
        mtl, mtl_hash = _read_mtl(mtl_path) if mtl_path.is_file() else ({}, None)
        used_names = {mesh.get("name", "") for mesh in document.get("meshes", ())}
        if mtl and not used_names.issubset(mtl):
            raise ValueError(f"GLB mesh names lack exact MTL matches: {sorted(used_names - mtl.keys())}")
        resources = {mtl_path.parent / mtl[name]["map_Pr"] for name in used_names
                     if name in mtl and "map_Pr" in mtl[name]}
        resources.update(original.parent / image["uri"] for image in document.get("images", ())
                         if image.get("uri") and not image["uri"].startswith("data:"))
        inputs = {"policy": MATERIAL_RECOVERY_POLICY, "fallback": self.fallback_policy,
                  "category": record.get("category", "unknown"), "asset": _stat(original),
                  "gltf_json": _digest(document), "mtl": _stat(mtl_path) if mtl else None,
                  "mtl_sha256": mtl_hash, "resources": [_stat(p) for p in sorted(resources)]}
        key = _digest(inputs)
        directory = self.root / key[:2]
        directory.mkdir(exist_ok=True)
        path = directory / f"{key}.glb"
        result, patched, payloads = self._restore(
            document, binary_length, original, mtl_path, mtl, inputs["category"], path, key,
        )
        _write_glb(path, patched, original, binary_offset, binary_length, payloads)
        return result

    def _prepare_art(self, record: dict) -> CachedAsset:
        from .art_materials import ART_MATERIAL_POLICY, material_texture_paths, restore_art_materials

        model = record["model"]
        original = Path((record.get("material_recovery") or {}).get("original_path") or model["path"]).expanduser().resolve()
        textures = material_texture_paths(Path(model["material_usda"])) if model.get("material_usda") else []
        inputs = {"policy": ART_MATERIAL_POLICY, "asset": _stat(original),
                  "dependencies": [_stat(Path(path)) for path in model.get("dependencies", ())],
                  "textures": [_stat(path) for path in textures]}
        key = _digest(inputs)
        # Architecture is observed only through the original RGB, and is not
        # eligible for an object texture target. Missing optional overlays keep
        # a source mesh's vertex colors and native default material.
        if record.get("is_background", False) or not model.get("material_json"):
            result = CachedAsset(str(original), key, True, "art_source_vertex_colors",
                                 original_path=str(original), policy=ART_MATERIAL_POLICY)
        else:
            directory = self.root / key[:2]
            directory.mkdir(exist_ok=True)
            path = directory / f"{key}.glb"
            document, offset, length = _read_glb(original)
            with original.open("rb") as stream:
                stream.seek(offset)
                binary = stream.read(length)
            patched, payloads, eligible = restore_art_materials(document, binary, record)
            reasons = () if eligible else ("unsupported_source_transparency",)
            result = CachedAsset(str(path), key, eligible, "art_authored_materials", reasons,
                                 str(original), ART_MATERIAL_POLICY)
            _write_glb(path, patched, original, offset, length, payloads)
        return result

    def _restore(self, document, binary_length, original, mtl_path, mtl, category, path, key):
        patched = deepcopy(document)
        payloads = []
        cursor = binary_length
        reasons = set()
        eligible = True

        def add_image(payload: bytes, mime_type: str) -> int:
            nonlocal cursor
            views = patched.setdefault("bufferViews", [])
            view = len(views)
            views.append({"buffer": 0, "byteOffset": cursor, "byteLength": len(payload)})
            payload += b"\0" * (-len(payload) % 4)
            payloads.append(payload)
            cursor += len(payload)
            images = patched.setdefault("images", [])
            index = len(images)
            images.append({"bufferView": view, "mimeType": mime_type})
            return index

        # Keep external base-color images usable after moving into the cache.
        for image in list(patched.get("images", ())):
            uri = image.get("uri")
            if not uri or uri.startswith("data:"):
                continue
            resource = original.parent / uri
            mime = image.get("mimeType", "image/png" if resource.suffix.lower() == ".png" else "image/jpeg")
            index = add_image(resource.read_bytes(), mime)
            image.clear()
            image.update(patched["images"].pop(index))

        textures = {}
        material_indices = {}
        original_materials = document.get("materials", [])
        patched["materials"] = []
        for mesh in patched.get("meshes", ()):
            authored = mtl.get(mesh.get("name", ""), {})
            transparent = (authored.get("d", 1.0) < 1.0 or authored.get("Tr", 0.0) > 0.0
                           or int(authored.get("illum", 2)) in {4, 6, 7, 9})
            if transparent:
                eligible = False
                reasons.add("unsupported_source_transparency")
            for primitive in mesh["primitives"]:
                old_index = primitive.get("material")
                old = original_materials[old_index] if old_index is not None else {}
                material, omitted, opaque = _opaque_material(old)
                eligible &= opaque
                reasons.update(omitted)
                pbr = material["pbrMetallicRoughness"]
                roughness, metallic = _fallback(pbr, category)
                if "metallicRoughnessTexture" in pbr:
                    roughness = float(pbr.get("roughnessFactor", 1.0))
                    metallic = float(pbr.get("metallicFactor", 1.0))
                pbr["metallicFactor"] = authored.get("Pm", metallic)
                pbr["roughnessFactor"] = authored.get("Pr", roughness)
                if "map_Pr" in authored:
                    if "TEXCOORD_0" not in primitive["attributes"]:
                        raise ValueError(f"map_Pr requires source TEXCOORD_0: {original}, {mesh['name']}")
                    texture_path = mtl_path.parent / authored["map_Pr"]
                    if texture_path not in textures:
                        index = add_image(_roughness_png(texture_path), "image/png")
                        texture_list = patched.setdefault("textures", [])
                        textures[texture_path] = len(texture_list)
                        # glTF defaults use repeating UV0 and linear data sampling.
                        texture_list.append({"source": index})
                    pbr["metallicRoughnessTexture"] = {"index": textures[texture_path], "texCoord": 0}
                    pbr["roughnessFactor"] = authored.get("Pr", 1.0)
                    reasons.add("restored_linear_map_Pr")
                elif "Pr" in authored and "Pm" in authored:
                    pbr.pop("metallicRoughnessTexture", None)
                identity = _digest(material)
                if identity not in material_indices:
                    material_indices[identity] = len(patched["materials"])
                    patched["materials"].append(material)
                primitive["material"] = material_indices[identity]
        patched["buffers"][0]["byteLength"] = cursor
        # All material extensions were removed from this six-channel contract.
        for field in ("extensionsUsed", "extensionsRequired"):
            if field in patched:
                patched[field] = [name for name in patched[field] if not name.startswith("KHR_materials_")]
        provenance = "source_mtl" if mtl else "synthetic_fallback"
        if not mtl:
            reasons.add("no_source_mtl_semantic_fallback")
        result = CachedAsset(str(path), key, bool(eligible), provenance, tuple(sorted(reasons)), str(original))
        return result, patched, payloads

    def prepare_scene(self, scene: dict) -> dict:
        result = deepcopy(scene)
        records = [record for record in result["objects"] if record.get("model", {}).get("path")]
        workers = min(self.workers, len(records))
        if workers > 1:
            # Independent PNG encoding and asset I/O can overlap. prepare()
            # keeps the existing per-key file lock for repeated/shared assets.
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage3-material") as pool:
                assets = list(pool.map(self.prepare, records))
        else:
            assets = [self.prepare(record) for record in records]
        # Keep record/identity order stable and do not mutate input records
        # while worker threads may still be reading them.
        identities = []
        for record, asset in zip(records, assets):
            record["model"]["path"] = asset.path
            record["material_recovery"] = asdict(asset)
            identities.append([record.get("object_id"), record.get("mask_id"), asset.key])
        from .art_materials import ART_MATERIAL_POLICY
        policy = ART_MATERIAL_POLICY if result.get("subset") == "art" else MATERIAL_RECOVERY_POLICY
        fallback = "art_source_vertex_colors" if result.get("subset") == "art" else self.fallback_policy
        result["material_recovery"] = {"policy": policy,
                                        "key": _digest(identities), "fallback": fallback}
        return result
