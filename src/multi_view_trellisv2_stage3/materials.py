"""Adapt color and multi-material meshes without collapsing their appearance."""
from __future__ import annotations

from copy import deepcopy

import numpy as np


def material_groups(geometry, *, vertex_colors_linear=False):
    """Yield meshes with one PBR-compatible material and explicit UVs.

    O-Voxel only consumes texture visuals. Bake color-only meshes into small
    per-triangle atlas patches; keep corner colors separate across face seams.
    Bounded batches avoid allocating one enormous atlas for a scan.
    """
    import trimesh
    from PIL import Image

    visual = geometry.visual
    material = getattr(visual, "material", None)
    if isinstance(material, trimesh.visual.material.MultiMaterial):
        ids = visual.face_materials
        if ids is None or len(ids) != len(geometry.faces):
            raise ValueError("multi-material mesh is missing per-face material IDs")
        for index in np.unique(ids):
            if index < 0 or index >= len(material.materials):
                raise ValueError(f"invalid face material ID: {index}")
            part = trimesh.Trimesh(
                vertices=geometry.vertices, faces=geometry.faces[np.asarray(ids) == index],
                visual=trimesh.visual.TextureVisuals(uv=visual.uv, material=material.materials[index]),
                process=False,
            )
            yield from material_groups(part, vertex_colors_linear=vertex_colors_linear)
        return
    native_colors = (getattr(visual, "vertex_attributes", {}).get("color")
                     if vertex_colors_linear else None)
    if visual.kind not in ("vertex", "face") and native_colors is None:
        yield geometry
        return

    faces = np.asarray(geometry.faces)
    # 16x16 patches, with a two-pixel gutter and an affine RGB(A) ramp.
    patch = 16
    yy, xx = np.mgrid[:patch, :patch]
    u, v = (xx - 2) / 11.0, (yy - 2) / 11.0
    for start in range(0, len(faces), 1024):
        selected = faces[start:start + 1024]
        if native_colors is not None:
            colors = np.asarray(native_colors)[selected].astype(np.float64)
            if np.issubdtype(np.asarray(native_colors).dtype, np.floating) and colors.max() <= 1.0:
                colors *= 255.0
            if colors.shape[-1] == 3:
                colors = np.concatenate((colors, np.full((*colors.shape[:-1], 1), 255.0)), axis=-1)
        elif visual.kind == "vertex":
            colors = np.asarray(visual.vertex_colors)[selected].astype(np.float64)
        else:
            colors = np.repeat(np.asarray(visual.face_colors)[start:start + len(selected), None], 3, axis=1).astype(np.float64)
        tiles = 1 << int(np.ceil(np.log2(max(1, int(np.ceil(np.sqrt(len(selected))))))))
        side = tiles * patch
        atlas = np.zeros((side, side, 4), dtype=np.uint8)
        uv = np.empty((len(selected), 3, 2), dtype=np.float64)
        for i, color in enumerate(colors):
            x, y = (i % tiles) * patch, (i // tiles) * patch
            ramp = color[0] + u[..., None] * (color[1] - color[0]) + v[..., None] * (color[2] - color[0])
            if vertex_colors_linear:
                # USD displayColor and glTF COLOR_0 are linear. Interpolate
                # before encoding into the sRGB atlas consumed by O-Voxel.
                ramp[..., :3] = linear_to_srgb(ramp[..., :3] / 255.0) * 255.0
            atlas[y:y + patch, x:x + patch] = np.clip(np.rint(ramp), 0, 255).astype(np.uint8)
            uv[i] = [(x + 2.5, y + 2.5), (x + 13.5, y + 2.5), (x + 2.5, y + 13.5)]
        uv /= side
        uv[..., 1] = 1 - uv[..., 1]
        pbr = deepcopy(material) if isinstance(material, trimesh.visual.material.PBRMaterial) else trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.full(4, 255, dtype=np.uint8),
            metallicFactor=0.0, roughnessFactor=1.0,
        )
        pbr.baseColorTexture = Image.fromarray(atlas)
        if np.any(colors[..., 3] < 255):
            pbr.alphaMode = "BLEND"
        elif pbr.alphaMode is None:
            pbr.alphaMode = "OPAQUE"
        yield trimesh.Trimesh(
            vertices=np.asarray(geometry.vertices)[selected].reshape(-1, 3),
            faces=np.arange(len(selected) * 3).reshape(-1, 3),
            visual=trimesh.visual.TextureVisuals(
                uv=uv.reshape(-1, 2),
                material=pbr,
            ),
            process=False,
        )


def srgb_to_linear(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1.0 / 2.4) - 0.055)


def canonicalize_base_color(material) -> None:
    """Bake glTF's linear RGB factor into an sRGB map before official O-Voxel.

    O-Voxel multiplies factor and byte texture values in the same numeric
    space. Official texture decoding/export treats the result as sRGB. A
    linear glTF factor must therefore be baked first to preserve Blender's
    source appearance. Alpha remains linear and follows alphaMode/cutoff.
    This changes only a copied target material, never the source GLB.
    """
    from PIL import Image

    factor = material.baseColorFactor
    if factor is None:
        return
    factor = np.asarray(factor, dtype=np.float64) / 255.0
    if np.all(factor[:3] == 1.0):
        return
    texture = material.baseColorTexture
    if texture is None:
        rgba = np.full((2, 2, 4), 255, dtype=np.uint8)
    else:
        if not isinstance(texture, Image.Image):
            texture = Image.fromarray(np.asarray(texture))
        rgba = np.array(texture.convert("RGBA"), dtype=np.uint8, copy=True)
    linear = srgb_to_linear(rgba[..., :3] / 255.0) * factor[:3]
    rgba[..., :3] = np.rint(linear_to_srgb(linear) * 255.0).astype(np.uint8)
    material.baseColorTexture = Image.fromarray(rgba)
    material.baseColorFactor = np.array([255, 255, 255, round(factor[3] * 255)], dtype=np.uint8)
