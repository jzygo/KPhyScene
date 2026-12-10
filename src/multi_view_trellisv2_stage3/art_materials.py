"""Replay ArticulateRoom's authored USD material bindings on its cached GLB.

The common reader has already posed the geometry. Material bindings, source UVs
and embedded PBR maps are added without changing its vertex or color buffers.
"""
from __future__ import annotations

from copy import deepcopy
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


ART_MATERIAL_POLICY = "art_authored_preview_surface_v2"


def _material_stage(usd_path: Path):
    from pxr import Usd

    return Usd.Stage.Open(str(usd_path))


def _texture_path(stage, shader) -> Path:
    from pxr import Sdf

    asset = shader.GetAttribute("inputs:file").Get()
    return Path(asset.resolvedPath or Sdf.ComputeAssetPathRelativeToLayer(stage.GetRootLayer(), asset.path)).resolve()


def material_texture_paths(usd_path: Path) -> list[Path]:
    stage = _material_stage(usd_path)
    return sorted({_texture_path(stage, prim) for prim in stage.Traverse()
                   if prim.GetAttribute("inputs:file") and prim.GetAttribute("inputs:file").Get()})


def _texture(stage, connection: str):
    from pxr import Sdf

    shader = stage.GetPrimAtPath(Sdf.Path(connection).GetPrimPath())
    with Image.open(_texture_path(stage, shader)) as image:
        values = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    color_space = shader.GetAttribute("inputs:sourceColorSpace").Get()
    if color_space == "sRGB":
        rgb = values[..., :3]
        values[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    scale = shader.GetAttribute("inputs:scale").Get()
    bias = shader.GetAttribute("inputs:bias").Get()
    values *= np.asarray(scale if scale is not None else (1, 1, 1, 1), dtype=np.float32)
    values += np.asarray(bias if bias is not None else (0, 0, 0, 0), dtype=np.float32)
    output = connection.rsplit(":", 1)[-1]
    values = values[..., :3] if output == "rgb" else values[..., "rgba".index(output)]
    wrap = {"repeat": 10497, "mirror": 33648, "clamp": 33071, "black": 33071}
    sampler = {"wrapS": wrap.get(str(shader.GetAttribute("inputs:wrapS").Get()), 10497),
               "wrapT": wrap.get(str(shader.GetAttribute("inputs:wrapT").Get()), 10497)}
    return values, sampler


def _resize(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if values.shape[:2] == size[::-1]:
        return values
    if values.ndim == 3:
        return np.stack([_resize(values[..., i], size) for i in range(values.shape[2])], axis=-1)
    return np.asarray(Image.fromarray(values.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))


def _triangles(document: dict, binary: bytes, primitive: dict) -> np.ndarray:
    accessor = document["accessors"][primitive["indices"]]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4"}.get(accessor["componentType"])
    if dtype is None or accessor["type"] != "SCALAR" or view.get("byteStride"):
        raise ValueError("art GLB requires packed unsigned triangle indices")
    offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    return np.frombuffer(binary, dtype=dtype, offset=offset, count=int(accessor["count"])).reshape(-1, 3)


def _bindings(metadata: dict, usd_path: Path, face_count: int, *, stage=None) -> tuple[np.ndarray, list[str]]:
    meshes = metadata["meshes"]
    if len(meshes) != 1:
        raise ValueError(f"expected one source mesh in {usd_path}")
    mesh = meshes[0]
    names = list(metadata["materials"])
    default = names.index(mesh["default_material"])
    ids = np.full(face_count, default, dtype=np.int32)
    assigned = np.zeros(face_count, dtype=bool)
    stage = stage if stage is not None else _material_stage(usd_path)
    for subset in mesh.get("material_subsets", ()):
        name = subset["prim_path"].rsplit("/", 1)[-1]
        prim = stage.GetPrimAtPath(subset["prim_path"])
        values = prim.GetAttribute("indices").Get() if prim else None
        if values is None:
            raise ValueError(f"material face binding {name!r} is absent from {usd_path}")
        indices = np.asarray(values, dtype=np.int64)
        if (len(indices) != int(subset["face_count"]) or np.any(indices < 0)
                or np.any(indices >= face_count) or len(np.unique(indices)) != len(indices)
                or assigned[indices].any()):
            raise ValueError(f"invalid or overlapping material faces in {usd_path}: {name}")
        ids[indices] = names.index(subset["material"])
        assigned[indices] = True
    return ids, names


def restore_art_materials(document: dict, binary: bytes, record: dict):
    """Return patched GLB JSON, appended BIN payloads and transparency status."""
    model = record["model"]
    metadata_path, usd_path = Path(model["material_json"]), Path(model["material_usda"])
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("format_version") != "articulate-room-material-1.0":
        raise ValueError(f"unsupported art material format: {metadata_path}")
    patched = deepcopy(document)
    if len(patched.get("meshes", ())) != 1 or len(patched["meshes"][0]["primitives"]) != 1:
        raise ValueError("art material conversion requires one ordered source mesh")
    mesh = patched["meshes"][0]
    primitive = mesh["primitives"][0]
    if primitive.get("mode", 4) != 4:
        raise ValueError("art material conversion requires triangular source geometry")
    triangles = _triangles(document, binary, primitive)
    stage = _material_stage(usd_path)
    ids, names = _bindings(metadata, usd_path, len(triangles), stage=stage)
    patched["materials"], mesh["primitives"] = [], []
    payloads = []
    cursor = len(binary)
    eligible = True

    def append(payload: bytes, **view_settings) -> int:
        nonlocal cursor
        views = patched.setdefault("bufferViews", [])
        index = len(views)
        views.append({"buffer": 0, "byteOffset": cursor, "byteLength": len(payload), **view_settings})
        payload += b"\0" * (-len(payload) % 4)
        payloads.append(payload)
        cursor += len(payload)
        return index

    def texture(values: np.ndarray, sampler: dict) -> dict:
        output = io.BytesIO()
        Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)).save(
            output, format="PNG", compress_level=1)
        view = append(output.getvalue())
        images = patched.setdefault("images", [])
        image_index = len(images)
        images.append({"bufferView": view, "mimeType": "image/png"})
        samplers = patched.setdefault("samplers", [])
        if sampler not in samplers:
            samplers.append(sampler)
        textures = patched.setdefault("textures", [])
        index = len(textures)
        textures.append({"source": image_index, "sampler": samplers.index(sampler)})
        return {"index": index, "texCoord": 0}

    uv_accessor = None

    def attach_uv(attributes: dict) -> None:
        nonlocal uv_accessor
        if uv_accessor is None:
            with np.load(model["source_path"], allow_pickle=False) as archive:
                uv = np.array(archive["uv"], dtype="<f4", copy=True)
            uv[:, 1] = 1.0 - uv[:, 1]
            view = append(uv.tobytes(), target=34962)
            accessors = patched.setdefault("accessors", [])
            uv_accessor = len(accessors)
            accessors.append({"bufferView": view, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        attributes["TEXCOORD_0"] = uv_accessor

    for index, name in enumerate(names):
        faces = triangles[ids == index]
        if not len(faces):
            continue
        source = metadata["materials"][name]
        if source.get("shader_id") != "UsdPreviewSurface":
            raise ValueError(f"unsupported art surface shader in {metadata_path}: {name}")
        inputs = source["inputs"]
        color = inputs.get("diffuseColor", {})
        connections = color.get("connections", ())
        vertex_color = bool(connections) and all("/VertexColor.outputs:result" in value for value in connections)
        opacity = float(inputs.get("opacity", {}).get("value", 1.0))
        eligible &= opacity >= 1.0
        rgb = [1.0] * 3 if vertex_color else color.get("value", [0.65] * 3)
        material = {
            "name": name.rsplit("/", 1)[-1], "doubleSided": True,
            "alphaMode": "OPAQUE" if opacity >= 1.0 else "BLEND",
            "pbrMetallicRoughness": {
                "baseColorFactor": [*rgb, opacity],
                "roughnessFactor": float(inputs.get("roughness", {}).get("value", 0.5)),
                "metallicFactor": float(inputs.get("metallic", {}).get("value", 0.0)),
            },
        }
        maps = {}
        for channel in ("diffuseColor", "roughness", "metallic", "opacity", "normal"):
            links = inputs.get(channel, {}).get("connections", ())
            if links and not (channel == "diffuseColor" and vertex_color):
                maps[channel] = _texture(stage, links[0])
        pbr = material["pbrMetallicRoughness"]
        if "diffuseColor" in maps or "opacity" in maps:
            base_maps = [maps[k][0] for k in ("diffuseColor", "opacity") if k in maps]
            size = (max(v.shape[1] for v in base_maps), max(v.shape[0] for v in base_maps))
            rgba = np.ones((*size[::-1], 4), dtype=np.float32)
            rgba[..., :3] = (_resize(maps["diffuseColor"][0], size) if "diffuseColor" in maps else rgb)
            if "opacity" in maps:
                rgba[..., 3] = _resize(maps["opacity"][0], size)
                eligible &= bool(np.all(rgba[..., 3] >= 1.0))
            else:
                rgba[..., 3] = opacity
            linear = np.clip(rgba[..., :3], 0, 1)
            rgba[..., :3] = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1/2.4) - 0.055)
            sampler = maps["diffuseColor"][1] if "diffuseColor" in maps else maps["opacity"][1]
            pbr["baseColorTexture"] = texture(rgba, sampler)
            pbr["baseColorFactor"] = [1.0] * 4
            material["alphaMode"] = "OPAQUE" if np.all(rgba[..., 3] >= 1.0) else "BLEND"
        if "roughness" in maps or "metallic" in maps:
            mr_maps = [maps[k][0] for k in ("roughness", "metallic") if k in maps]
            size = (max(v.shape[1] for v in mr_maps), max(v.shape[0] for v in mr_maps))
            packed = np.ones((*size[::-1], 3), dtype=np.float32)
            for channel, component in (("roughness", 1), ("metallic", 2)):
                factor = channel + "Factor"
                packed[..., component] = _resize(maps[channel][0], size) if channel in maps else pbr[factor]
                pbr[factor] = 1.0
            sampler = maps["roughness"][1] if "roughness" in maps else maps["metallic"][1]
            pbr["metallicRoughnessTexture"] = texture(packed, sampler)
        if "normal" in maps:
            values, sampler = maps["normal"]
            material["normalTexture"] = texture((values + 1.0) / 2.0, sampler)
        material_index = len(patched["materials"])
        patched["materials"].append(material)
        new = deepcopy(primitive)
        if not vertex_color:
            new["attributes"].pop("COLOR_0", None)
        elif "COLOR_0" not in new["attributes"]:
            raise ValueError(f"art material requires missing vertex colors: {metadata_path}")
        if maps:
            attach_uv(new["attributes"])
        values = np.ascontiguousarray(faces.reshape(-1), dtype="<u4")
        payload = values.tobytes()
        view = append(payload, target=34963)
        accessors = patched.setdefault("accessors", [])
        new["indices"] = len(accessors)
        accessors.append({"bufferView": view, "componentType": 5125, "count": len(values), "type": "SCALAR"})
        new["material"] = material_index
        mesh["primitives"].append(new)
    patched["buffers"][0]["byteLength"] = cursor
    return patched, payloads, bool(eligible)
