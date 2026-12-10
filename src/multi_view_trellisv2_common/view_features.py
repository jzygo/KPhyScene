"""Mask, RGB and visible-world features for region-based camera selection."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .coordinate_adapter import camera_to_world_opencv


class Source:
    def __init__(self, root: Path):
        self.root = root

    def path(self, frame: dict, kind: str) -> Path:
        value = Path(frame[kind]["path"])
        return value if value.is_absolute() else self.root / value

    def load_rgb(self, frame):
        with Image.open(self.path(frame, "rgb")) as im:
            return np.asarray(im.convert("RGB")).copy()

    def load_instance_id(self, frame):
        with Image.open(self.path(frame, "instance_id")) as im:
            return np.asarray(im).copy()

    def load_metric_depth(self, frame):
        encoding = frame["depth"].get("encoding", "")
        if encoding != "uint16_png_camera_z_millimeter_zero_invalid":
            raise ValueError(f"Unsupported depth encoding: {encoding}")
        with Image.open(self.path(frame, "depth")) as im:
            return np.asarray(im, dtype=np.float32) * 0.001


@dataclass
class Features:
    root: Path
    scene: dict
    frames: list
    ids: np.ndarray
    area: np.ndarray
    central: np.ndarray
    completeness: np.ndarray
    separation: np.ndarray
    points: list
    point_ids: list
    poses: np.ndarray
    pitch_score: np.ndarray
    exposure: np.ndarray
    depth_valid: np.ndarray
    raw_counts: list
    raw_pixels: np.ndarray


def read_features(root: Path, scene: dict, foreground_ids, *, workers=4, resolution=256, use_depth=True, source=None) -> Features:
    root = root.resolve()
    frames = sorted(scene["frames"], key=lambda f: int(f["view_index"]))
    indices = [int(f["view_index"]) for f in frames]
    if not frames or len(indices) != len(set(indices)):
        raise ValueError("Frames must be nonempty with unique view_index values")
    ids = np.array(sorted(int(mid) for mid in foreground_ids), dtype=int)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate object mask_id")
    source = Source(root) if source is None else source
    poses = np.array([camera_to_world_opencv(f["camera"], scene["subset"]) for f in frames])

    def measure(item):
        i, frame = item
        raw = source.load_instance_id(frame)
        if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer) or raw.min() < 0:
            raise ValueError("Instance masks must be nonnegative 2D integer arrays")
        values, counts = np.unique(raw, return_counts=True)
        raw_counts = dict(zip(map(int, values), map(int, counts)))
        h, w = raw.shape
        # Nearest-neighbour sampling uses actual source pixel centres for rays.
        ys = np.minimum(((np.arange(min(h, resolution)) + .5) * h / min(h, resolution)).astype(int), h-1)
        xs = np.minimum(((np.arange(min(w, resolution)) + .5) * w / min(w, resolution)).astype(int), w-1)
        mask = raw[np.ix_(ys, xs)]
        yy, xx = np.meshgrid(ys + .5, xs + .5, indexing="ij")
        center_weight = np.exp(-(((xx/w-.5)/.4)**2 + ((yy/h-.5)/.4)**2)/2)
        depth = source.load_metric_depth(frame) if use_depth else None
        if depth is not None and depth.shape != raw.shape:
            raise ValueError("Depth/mask resolution mismatch")
        z = depth[np.ix_(ys, xs)] if depth is not None else None
        # Per-object contour fraction occluded by a nearer, different instance.
        behind = np.zeros(mask.shape, dtype=bool)
        if z is not None:
            for dy, dx in [(1,0),(-1,0),(0,1),(0,-1)]:
                nz = ndimage.shift(z, (dy,dx), order=0, mode="constant", cval=0)
                nm = ndimage.shift(mask, (dy,dx), order=0, mode="constant", cval=-1)
                behind |= (mask != nm) & (nz > 0) & (z > nz + np.maximum(.015, z*.01))
        area, central, complete, separate = (np.zeros(len(ids)) for _ in range(4))
        for j, mid in enumerate(ids):
            m = mask == mid
            area[j] = raw_counts.get(int(mid), 0) / raw.size
            if not m.any():
                continue
            central[j] = center_weight[m].mean()
            edge = m & ~ndimage.binary_erosion(m)
            perimeter = max(int(edge.sum()), 1)
            border_pixels = int(m[0].sum()+m[-1].sum()+m[1:-1,0].sum()+m[1:-1,-1].sum())
            # Smooth contact-length penalty, rather than rejecting every
            # boundary-touching object (tables/chairs routinely touch edges).
            complete[j] = np.exp(-4.0 * border_pixels / perimeter)
            separate[j] = 1 - min(1., 2.0 * float((behind & edge).sum()) / perimeter) if z is not None else 1.
        active = np.isin(mask, ids)
        valid = active & np.isfinite(z) & (z > 0) if z is not None else np.zeros(mask.shape, bool)
        points = np.empty((0, 3))
        point_ids = np.empty(0, int)
        if valid.any():
            k = np.asarray(frame["camera"]["intrinsic"], float)
            if list(frame["camera"]["resolution"]) != [w, h]:
                raise ValueError("Camera resolution does not match source image")
            pixels = np.stack([xx[valid], yy[valid], np.ones(valid.sum())], 1)
            xyz = (pixels @ np.linalg.inv(k).T) * z[valid, None]
            points = xyz @ poses[i,:3,:3].T + poses[i,:3,3]
            point_ids = mask[valid].astype(int)
            # Keep the footprint inexpensive and deterministic.
            stride = max(1, len(points)//4096)
            points, point_ids = points[::stride], point_ids[::stride]
        rgb = source.load_rgb(frame)
        if rgb.shape != (*raw.shape, 3):
            raise ValueError("RGB/mask resolution mismatch")
        rgb = np.asarray(Image.fromarray(rgb).resize((mask.shape[1], mask.shape[0])), float) / 255
        luma = rgb @ np.array([.2126,.7152,.0722])
        extreme = ((luma < .025) | (luma > .985))[active]
        exposure = 1 - float(extreme.mean()) if extreme.size else 0.
        return area, central, complete, separate, points, point_ids, exposure, float(valid.sum()/max(active.sum(),1)), raw_counts, raw.size

    with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
        rows = list(pool.map(measure, enumerate(frames)))
    cols = list(zip(*rows))
    pitch = np.degrees(np.arcsin(np.clip(np.abs(poses[:,2,2]),0,1)))
    return Features(root, scene, frames, ids, *(np.array(cols[i]) for i in range(4)),
                    list(cols[4]), list(cols[5]), poses,
                    np.exp(-(np.maximum(0,pitch-40)/35)**2),
                    np.array(cols[6]), np.array(cols[7]), list(cols[8]), np.array(cols[9]))

