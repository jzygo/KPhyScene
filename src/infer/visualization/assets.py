"""Preserve native Art material layers, including USDC and texture bindings."""

from pathlib import Path

import numpy as np
from multi_view_trellisv2_common.art import _transform, load_object_mesh

from ..io import read_json


def native_art_asset(record, destination):
    from pxr import Sdf, Usd, UsdGeom, UsdUtils, Vt

    source = Path(record["model"]["material_usda"])
    metadata = read_json(record["model"]["material_json"])
    if len(metadata["meshes"]) != 1:
        raise ValueError("Native Art overlay must describe exactly one mesh")
    stage = Usd.Stage.Open(str(source))
    layer = stage.Flatten()

    def absolute_asset(value):
        if not value or "://" in value or Path(value).is_absolute():
            return value
        path = (source.parent / value).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)

    UsdUtils.ModifyAssetPaths(layer, absolute_asset)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    vertices, faces, colors = load_object_mesh(record)
    vertices = _transform(vertices, np.asarray(record["world_from_model"]))
    mesh = UsdGeom.Mesh.Get(stage, metadata["meshes"][0]["prim_path"])
    if not mesh:
        raise ValueError(f"Missing overlay geometry: {source}")
    ancestor = mesh.GetPrim()
    while ancestor and not ancestor.IsPseudoRoot():
        xform = UsdGeom.Xformable(ancestor)
        if xform:
            xform.ClearXformOpOrder()
        ancestor = ancestor.GetParent()
    mesh.CreatePointsAttr().Set(
        Vt.Vec3fArray.FromNumpy(np.asarray(vertices, np.float32))
    )
    mesh.CreateFaceVertexCountsAttr().Set([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel())
    )
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr().Set(True)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    primvars.CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    ).Set(Vt.Vec3fArray.FromNumpy(colors))
    with np.load(record["art"]["mesh"]) as data:
        if "uv" in data:
            uv = np.asarray(data["uv"], np.float32).reshape(-1, 2)
            interpolation = (
                UsdGeom.Tokens.vertex
                if len(uv) == len(vertices)
                else UsdGeom.Tokens.faceVarying
            )
            if len(uv) not in {len(vertices), 3 * len(faces)}:
                raise ValueError("Native UV topology differs from source geometry")
            primvars.CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation
            ).Set(Vt.Vec2fArray.FromNumpy(uv))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not layer.Export(str(destination)):
        raise RuntimeError(f"Failed to export {destination}")
    return destination
