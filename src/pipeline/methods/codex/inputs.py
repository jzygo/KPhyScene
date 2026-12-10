"""Export an allowlisted observation bundle, never a source scene manifest."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from depth_to_translation.data import _normalize_background_registry, filter_boundary_background_mask_ids
from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv, compile_camera_intrinsics
from pipeline.runtime.io import _json_dump


# A signed label avoids collisions with any original nonnegative foreground ID.
BACKGROUND_MASK_ID = -1
RESOURCE_ROOTS = (
    "/home/jizy/project/phys_world/checkpoints/TRELLISv2",
    "/data2/jizy/isaac_sim",
    "/home/jizy/tool/blender",
)
PYTHON_ROOT = "/home/jizy/anaconda3"


@dataclass(frozen=True)
class PreparedBundle:
    root: Path
    foreground_ids: tuple[int, ...]
    boundary_ids: tuple[int, ...]
    hashes: dict[str, str]


def selected_masks(source, masks):
    """Reuse the evaluator's semantic and all-visible-view boundary policy."""
    masks = np.asarray(masks)
    if masks.ndim != 3 or len(masks) != len(source.frames) or masks.dtype.kind not in "iu":
        raise ValueError("Codex requires integer instance rasters matching selected views")
    registry = _normalize_background_registry(source.scene["objects"])
    foreground = {int(obj["mask_id"]) for obj in registry if not obj["is_background"]}
    if any(value < 0 or value > np.iinfo(np.int32).max for value in foreground):
        raise ValueError("foreground mask IDs must fit nonnegative int32")
    boundary = filter_boundary_background_mask_ids(masks, foreground)
    kept = sorted((foreground - boundary) & set(map(int, np.unique(masks))))
    # Unregistered pixels, semantic background, and filtered objects all share -1.
    result = np.full(masks.shape, BACKGROUND_MASK_ID, dtype=np.int32)
    keep = np.isin(masks, kept)
    result[keep] = masks[keep]
    return result, tuple(kept), tuple(sorted(boundary))


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def prepare_bundle(inputs, root):
    root = Path(root).absolute()
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or any(root.iterdir()):
        raise ValueError("Codex data directory must be empty before observation export")
    source = inputs.source
    if source.subset not in {"process", "art"} or not 1 <= len(source.frames) <= 16:
        raise ValueError("Codex accepts only process/art with at most 16 selected views")
    if len(set(source.view_indices)) != len(source.frames):
        raise ValueError("Codex selected view indices must be unique")
    if inputs.depth.source not in {"gt", "da3"}:
        raise ValueError("Codex depth must come from the shared GT/DA3 provider")
    masks, kept, boundary = selected_masks(source, inputs.instances)
    rgb = np.asarray(inputs.rgb)
    depths = _numpy(inputs.depth.depth).astype(np.float32)
    if depths.shape != masks.shape or rgb.shape != (*masks.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB, mask and depth must have the same selected-view raster dimensions")
    intrinsics = _numpy(inputs.depth.intrinsics)
    truth_intrinsics = compile_camera_intrinsics(source.frames, masks.shape[-2:])
    truth_intrinsics[:, :2, 2] -= 0.5
    if not np.allclose(intrinsics, truth_intrinsics, atol=1e-4):
        raise ValueError("Codex inputs must use GT intrinsics")
    cameras = np.stack([camera_to_world_opencv(frame["camera"], source.source_subset) for frame in source.frames])
    relative = np.linalg.inv(cameras) @ cameras[0]
    if not np.allclose(_numpy(inputs.depth.camera_from_first), relative, atol=1e-4):
        raise ValueError("Codex inputs must use GT extrinsics")
    if not np.isfinite(depths).all() or (depths < 0).any():
        raise ValueError("prepared depth must be finite, nonnegative camera-Z values")
    for name in ("selected_rgb", "selected_masks", "selected_depth", "code", "objects"):
        (root / name).mkdir()
    views = []
    for position, frame in enumerate(source.frames):
        index = int(frame["view_index"])
        stem = f"view_{index:04d}"
        paths = dict(rgb=f"selected_rgb/{stem}.png", mask=f"selected_masks/{stem}.npy",
                     depth=f"selected_depth/{stem}.npy")
        # Re-encode pixels: copying source PNG/JPEG metadata can leak filenames.
        Image.fromarray(rgb[position]).save(root / paths["rgb"])
        np.save(root / paths["mask"], masks[position], allow_pickle=False)
        np.save(root / paths["depth"], depths[position], allow_pickle=False)
        views.append(dict(view_index=index, **paths, width=masks.shape[2], height=masks.shape[1],
                          intrinsics=intrinsics[position].tolist(),
                          camera_to_world=cameras[position].tolist(),
                          world_to_camera=np.linalg.inv(cameras[position]).tolist()))
    # Explicit whitelist: never serialize source.frames, scene, selection, depth
    # metadata (which contains truth_depth), object names, poses, boxes or paths.
    _json_dump(root / "cameras.json", dict(
        schema="codex_observations_v1", background_mask_id=BACKGROUND_MASK_ID,
        foreground_mask_ids=list(kept), depth_source=inputs.depth.source,
        depth_convention="camera_z", depth_unit="metre", invalid_depth_value=0,
        camera_axes=dict(right="+X", down="+Y", forward="+Z"),
        world_axes="right-handed, +Z up", matrix_convention="row-major arrays, column vectors",
        pixel_convention="integer pixel indices: u=column, v=row; K already includes the pixel-centre shift",
        unprojection="p_camera = depth[v,u] * inverse(K) @ [u,v,1]; p_world = camera_to_world @ [p_camera,1]",
        views=views))
    _json_dump(root / "object_transform.template.json", dict(
        mask_id=None, world_glb="world.glb", glb_coordinate_system="world",
        object_to_world=np.eye(4).tolist()))
    from .prompt import build_prompt
    (root / "prompt.txt").write_text(build_prompt(root, inputs.depth.source), encoding="utf-8")
    bundle = PreparedBundle(root, kept, boundary, _hashes(root))
    audit_bundle(bundle)
    return bundle


def audit_bundle(bundle, *, after_inference=False):
    """Fail closed on stale outputs, links, extra files or changed observations."""
    root = bundle.root
    expected_dirs = {"selected_rgb", "selected_masks", "selected_depth", "code", "objects"}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(f"Codex bundle cannot contain linked assets: {relative}")
        generated = after_inference and relative.parts[0] in {"code", "objects"}
        if generated:
            continue
        if path.is_dir() and str(relative) in expected_dirs:
            continue
        if not path.is_file() or str(relative) not in bundle.hashes:
            raise ValueError(f"unexpected pre-inference data: {relative}")
    for name, digest in bundle.hashes.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Codex observation changed: {name}")
