"""Read the paired 3D-FRONT test export as single-view pipeline inputs.

The source has 11 differently shaded views per room. Exactly one is selected
before observation preparation; its RGB, instance IDs, depth and camera stay
together. No source data is modified and no GT mesh is loaded for inference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
from typing import AbstractSet, Any

import numpy as np
from PIL import Image


SUBSET = "3DFRONT"
DISTANCE_UNIT = "3DFRONT_source_scene_unit"
_OBJECT = re.compile(r"(?P<category>.+)_(?P<asset>[0-9a-fA-F-]{36})_(?P<id>[1-9][0-9]*)\.glb$")
_WORLD_FROM_GLB = np.array([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
_BLENDER_FROM_CV = np.diag([1., -1, -1, 1])


def _room_paths(paths: Any, scene_id: str) -> tuple[Path, Path]:
    parts = scene_id.split("__")
    if len(parts) != 3 or parts[0] != SUBSET or any(
        not part or part in {".", ".."} or "/" in part or "\\" in part for part in parts[1:]
    ):
        raise ValueError(f"invalid 3DFRONT scene ID: {scene_id}")
    relative = Path(parts[1]) / parts[2]
    return (Path(paths.front3d_render_root).expanduser().resolve() / relative,
            Path(paths.front3d_scene_root).expanduser().resolve() / relative)


def _objects(room: Path) -> list[dict[str, Any]]:
    records = []
    seen = set()
    for path in sorted(room.glob("*.glb")):
        match = _OBJECT.fullmatch(path.name)
        if match is None:
            continue  # Unnumbered architecture (others.glb, ceil.glb, ...).
        mask_id = int(match["id"])
        if mask_id in seen:
            raise ValueError(f"duplicate instance ID {mask_id} below {room}")
        seen.add(mask_id)
        records.append({
            "mask_id": mask_id, "object_id": path.stem,
            "category": match["category"], "is_background": False,
            "model": {"path": str(path.resolve())},
            # GLB node transforms are flattened by the existing GT loader;
            # this pose then changes Y-up to render-world Z-up exactly once.
            "world_from_canonical_model_dataset_z_up": _WORLD_FROM_GLB.tolist(),
        })
    return records


def _locations(room: Path, metadata: dict, rgb_variant: str = "rerender") -> list[dict]:
    result, seen = [], set()
    for location in metadata["locations"]:
        index = int(location["index"])
        if index < 0 or index in seen:
            raise ValueError(f"invalid/duplicate camera index {index}: {room}")
        seen.add(index)
        if location.get("camera_type") != "PERSP":
            continue
        # The old frames[].name values were not updated after renumbering.
        # locations[].index matches the files actually shipped in this data.
        if all((room / f"{prefix}_{index:04d}.{suffix}").is_file()
               for prefix, suffix in ((rgb_variant, "webp"), ("semantic", "png"), ("depth", "exr"))):
            result.append(location)
    return sorted(result, key=lambda loc: int(loc["index"]))


def discover_scenes(paths: Any, *, room_ids: AbstractSet[str] | None = None) -> list[str]:
    render_root = Path(paths.front3d_render_root).expanduser().resolve()
    scene_root = Path(paths.front3d_scene_root).expanduser().resolve()
    for root in (render_root, scene_root):
        if not root.is_dir():
            raise FileNotFoundError(f"3DFRONT root does not exist: {root}")
    scenes = []
    for meta_path in sorted(render_root.glob("*/*/meta.json")):
        relative = meta_path.parent.relative_to(render_root)
        if room_ids is not None and relative.as_posix() not in room_ids:
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if _objects(scene_root / relative) and _locations(meta_path.parent, metadata):
            scenes.append(f"{SUBSET}__{relative.parts[0]}__{relative.parts[1]}")
    return scenes


def _read_depth(path: Path) -> np.ndarray:
    # OpenCV is already available in the inference environment. Enable its
    # EXR reader before import; no renderer or model inference is needed.
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("3DFRONT EXR input requires opencv-python with OpenEXR support") from exc
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"could not decode EXR depth: {path}")
    if depth.ndim == 3:
        if not np.allclose(depth, depth[..., :1], equal_nan=True):
            raise ValueError(f"expected replicated scalar depth channels: {path}")
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"expected a scalar depth image: {path}")
    # 65504 is the exported half-float background sentinel, not a surface.
    return np.where(np.isfinite(depth) & (depth > 0) & (depth < 65504), depth, 0).astype(np.float32)


def prepare_scene(paths: Any, scene_id: str, output: Path, *, seed: int, view_count: int,
                  rgb_variant: str = "rerender") -> Path:
    """Materialize one formal frame so the existing DTT reader can be reused.

    All lengths retain source scene units (physical metre calibration is not
    provided by this export). Depth PNG's 0.001 scale is an encoding choice.
    """
    if view_count != 1:
        raise ValueError("3DFRONT supports single-view inference only (view_count must be 1)")
    if rgb_variant not in ("render", "rerender"):
        raise ValueError(f"invalid 3DFRONT RGB variant: {rgb_variant}")
    render_room, mesh_room = _room_paths(paths, scene_id)
    metadata = json.loads((render_room / "meta.json").read_text(encoding="utf-8"))
    objects = _objects(mesh_room)
    if not objects:
        raise ValueError(f"3DFRONT scene has no numbered GT object meshes: {scene_id}")
    known_ids = {record["mask_id"] for record in objects}
    locations = _locations(render_room, metadata, rgb_variant)
    random.Random(seed).shuffle(locations)
    for location in locations:
        index = int(location["index"])
        with Image.open(render_room / f"semantic_{index:04d}.png") as image:
            mask = np.asarray(image).copy()  # Preserve palette indices, NOT palette RGB.
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"3DFRONT mask must contain integer instance IDs: {scene_id}/{index}")
        unknown = set(np.unique(mask)) - known_ids - {0}
        if unknown:
            raise ValueError(f"mask IDs have no GT meshes: {scene_id}/{index}: {sorted(unknown)}")
        if np.isin(mask, list(known_ids)).any():
            break
    else:
        raise ValueError(f"3DFRONT scene has no paired {rgb_variant} view with foreground instances: {scene_id}")

    source_rgb = render_room / f"{rgb_variant}_{index:04d}.webp"
    with Image.open(source_rgb) as image:
        rgba = image.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    width, height = rgb.size
    depth = _read_depth(render_room / f"depth_{index:04d}.exr")
    if mask.shape != (height, width) or depth.shape != mask.shape:
        raise ValueError(f"3DFRONT RGB/mask/depth resolutions differ: {scene_id}/{index}")
    encoded_depth = np.rint(depth.astype(np.float64) * 1000)
    if encoded_depth.max() > np.iinfo(np.uint16).max:
        raise ValueError(f"3DFRONT depth exceeds the reader's 16-bit depth range: {scene_id}/{index}")
    angle = float(metadata["camera_angle_x"])
    if not np.isfinite(angle) or not 0 < angle < np.pi:
        raise ValueError(f"invalid horizontal field of view: {scene_id}")
    focal = width / (2 * np.tan(angle / 2))
    camera = np.asarray(location["transform_matrix"], dtype=np.float64)
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError(f"invalid 3DFRONT camera pose: {scene_id}/{index}")
    camera_record = {
        "camera_to_world": (camera @ _BLENDER_FROM_CV).tolist(),
        "camera_axes": {"view": "+Z", "down": "+Y", "right": "+X"},
        "intrinsic": [[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]],
        "resolution": [width, height],
    }
    from pipeline.rendering.camera import camera_to_world_render

    camera_to_world_render(camera_record, SUBSET)  # Validate orthonormality too.
    root = Path(output).resolve() / scene_id
    for component in ("rgb", "instance_id", "depth"):
        (root / "render" / component).mkdir(parents=True, exist_ok=True)
    rgb.save(root / "render/rgb/0000.png")
    Image.fromarray(mask.astype(np.uint16)).save(root / "render/instance_id/0000.png")
    Image.fromarray(encoded_depth.astype(np.uint16)).save(root / "render/depth/0000.png")
    source = {
        "render_room": str(render_room), "mesh_room": str(mesh_room),
        "view_index": index, "rgb": str(source_rgb), "single_view_only": True,
        "depth_convention": "camera_z", "glb_axes": "Y_up", "world_axes": "Z_up",
        "distance_unit": DISTANCE_UNIT, "physical_scale_available": False,
    }
    payload = {
        "schema_version": "internscenes_formal_staging_v1", "scene_id": scene_id,
        "subset": SUBSET, "source": source,
        "scene": {"exported_views": 1, "units_in_meters": 1., "distance_unit": DISTANCE_UNIT},
        "objects": [{"mask_id": 0, "object_id": "background", "category": "background", "is_background": True}] + objects,
        "frames": [{
            "view_index": 0, "source_view_index": index, "camera": camera_record,
            **{name: {"path": str(root / f"render/{name}/0000.png")} for name in ("rgb", "instance_id", "depth")},
        }],
    }
    depth_metadata = {"schema_version": "prepared_metric_depth_v1", "depth_convention": "camera_z",
                      "distance_unit": DISTANCE_UNIT, "physical_scale_available": False,
                      "encoding_scale": .001}
    (root / "render/depth_metadata.json").write_text(json.dumps(depth_metadata, indent=2))
    (root / "scene_result.json").write_text(json.dumps(payload, indent=2))
    return root
