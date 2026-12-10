"""Exact O-Voxel shape-SLat target encoding with an on-demand cache."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import torch

from .config import ExperimentConfig
from .coordinates import (
    SHAPE_CACHE_KEY_VERSION,
    local_mesh_for_shape_encoder,
    shape_cache_key,
)


# Contract 8 retains the Stage1 DTT-centred cube instead of reframing its AABB.
# Older geometry/encoder contracts are treated as cache misses.
SHAPE_CACHE_CONTRACT_VERSION = 8


@dataclass
class ShapeLatentRecord:
    coords: torch.Tensor  # [N,3], stage2 flow coordinates
    feats: torch.Tensor  # [N,32], raw (not normalized) shape VAE latent
    key: str
    metadata: dict[str, Any]
    geometry_target: Any | None = None

    @property
    def tokens(self) -> int:
        return int(self.coords.shape[0])


def import_ovoxel_for_conversion():
    """Import O-Voxel while stubbing optional postprocess-only packages.

    The local FlexGEMM build is not needed by mesh-to-dual-grid conversion and
    is incompatible with the installed Triton autotuner.  O-Voxel and the
    lightweight ``Mesh`` representation import grid-sample/CuMesh symbols at
    module import time, although this shape-only path never calls them.  Keep
    minimal process-local stubs installed; TRELLIS sparse convolution is
    explicitly configured to spconv and therefore does not consume them.
    """

    if "o_voxel" in sys.modules:
        return sys.modules["o_voxel"]
    if "flex_gemm" not in sys.modules:
        flex_gemm = types.ModuleType("flex_gemm")
        ops = types.ModuleType("flex_gemm.ops")
        grid_sample = types.ModuleType("flex_gemm.ops.grid_sample")
        grid_sample.grid_sample_3d = lambda *args, **kwargs: None
        flex_gemm.ops = ops
        ops.grid_sample = grid_sample
        for name, module in {
            "flex_gemm": flex_gemm,
            "flex_gemm.ops": ops,
            "flex_gemm.ops.grid_sample": grid_sample,
        }.items():
            sys.modules[name] = module
    if "cumesh" not in sys.modules:
        sys.modules["cumesh"] = types.ModuleType("cumesh")
    import o_voxel
    return o_voxel


class ShapeLatentCache:
    def __init__(self, root: str | Path, *, resolution: int, max_tokens: int) -> None:
        self.root = Path(root).expanduser()
        self.resolution = int(resolution)
        self.flow_resolution = self.resolution // 16
        self.max_tokens = int(max_tokens)

    def path_for_key(self, key: str) -> Path:
        return self.root / f"shape_{self.resolution}" / key[:2] / f"{key}.npz"

    def key(self, sample: Any, obj: Any) -> str:
        return shape_cache_key(sample, obj, resolution=self.resolution)

    def path(self, sample: Any, obj: Any) -> Path:
        return self.path_for_key(self.key(sample, obj))

    def exists(self, sample: Any, obj: Any) -> bool:
        return self.path(sample, obj).is_file()

    def load(self, sample: Any, obj: Any) -> ShapeLatentRecord:
        key = self.key(sample, obj)
        path = self.path_for_key(key)
        if not path.is_file():
            raise FileNotFoundError(
                f"stage2 shape target cache is missing: {path}. Training will "
                "build missing targets online."
            )
        with np.load(path, allow_pickle=False) as pack:
            coords = np.asarray(pack["coords"], dtype=np.int32)
            feats = np.asarray(pack["feats"], dtype=np.float32)
            metadata_json = str(np.asarray(pack.get("metadata_json", "{}")).item())
        metadata = json.loads(metadata_json)
        contract = int(metadata.get("cache_contract_version", 0) or 0)
        if contract != SHAPE_CACHE_CONTRACT_VERSION:
            # FileNotFoundError keeps get_or_encode_shape_target treating this
            # as a miss, so the record is re-encoded with the fixed encoder and
            # atomically replaced instead of silently supervising with a
            # latent from the broken weight load.
            raise FileNotFoundError(
                f"refusing stale stage2 shape target at {path}: cache contract "
                f"{contract} does not match the current geometry/encoder contract "
                f"(expected {SHAPE_CACHE_CONTRACT_VERSION})"
            )
        self._validate(coords, feats, path)
        return ShapeLatentRecord(
            coords=torch.from_numpy(coords.copy()),
            feats=torch.from_numpy(feats.copy()),
            key=key,
            metadata=metadata,
        )

    def _validate(self, coords: np.ndarray, feats: np.ndarray, path: Path) -> None:
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"invalid cached coords in {path}: {coords.shape}")
        if feats.shape != (coords.shape[0], 32):
            raise ValueError(f"invalid cached feats in {path}: {feats.shape}")
        if not len(coords) or np.any(coords < 0) or np.any(coords >= self.flow_resolution):
            raise ValueError(
                f"cached coords in {path} are outside [0,{self.flow_resolution})"
            )
        if len(coords) > self.max_tokens:
            raise ValueError(
                f"cached target has {len(coords)} tokens, exceeding max_shape_tokens="
                f"{self.max_tokens}: {path}"
            )
        if not np.isfinite(feats).all():
            raise ValueError(f"cached shape target contains NaN/Inf: {path}")

    def save(self, record: ShapeLatentRecord) -> Path:
        path = self.path_for_key(record.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        coords = record.coords.detach().cpu().numpy().astype(np.uint8, copy=False)
        feats = record.feats.detach().cpu().numpy().astype(np.float32, copy=False)
        self._validate(coords, feats, path)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                coords=coords,
                feats=feats,
                metadata_json=np.asarray(
                    json.dumps(record.metadata, ensure_ascii=False, sort_keys=True)
                ),
            )
        os.replace(temporary, path)
        return path


@torch.inference_mode()
def encode_shape_target(
    encoder: torch.nn.Module,
    sample: Any,
    obj: Any,
    config: ExperimentConfig,
    *,
    device: torch.device | str,
    prepare_geometry_target: bool = True,
) -> ShapeLatentRecord:
    """Run the exact official flexible-dual-grid -> shape encoder path."""

    vertices, faces, mesh_path = local_mesh_for_shape_encoder(
        sample, obj, epsilon=float(config.data.mesh_clip_epsilon)
    )
    o_voxel = import_ovoxel_for_conversion()
    voxel_indices, dual_vertices, intersected = (
        o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices=torch.from_numpy(vertices).float().contiguous(),
            faces=torch.from_numpy(faces).int().contiguous(),
            grid_size=int(config.data.shape_resolution),
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            face_weight=1.0,
            boundary_weight=0.2,
            regularization_weight=1.0e-2,
            timing=False,
        )
    )
    resolution = int(config.data.shape_resolution)
    # Official data_toolkit/dual_grid.py stores vertex locations within each
    # active cell, not absolute canonical coordinates.
    dual_vertices = (dual_vertices * resolution - voxel_indices).clamp(0, 1)
    from trellis2.modules import sparse as sp  # lazy: backend configured by caller

    coords4 = torch.cat(
        [torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=1
    ).to(device=device, dtype=torch.int32)
    vertex_tensor = sp.SparseTensor(
        feats=dual_vertices.to(device=device, dtype=torch.float32), coords=coords4
    )
    intersect_tensor = vertex_tensor.replace(
        intersected.to(device=device, dtype=torch.bool)
    )
    latent = encoder(vertex_tensor, intersect_tensor, sample_posterior=False)
    coords = latent.coords[:, 1:].detach().cpu().to(torch.int32)
    feats = latent.feats.detach().cpu().float()
    raw_shape_tokens = int(coords.shape[0])
    max_shape_tokens = int(config.data.max_shape_tokens)
    if max_shape_tokens < 1:
        raise ValueError("max_shape_tokens must be positive")
    shape_target_downsampled = raw_shape_tokens > max_shape_tokens
    if shape_target_downsampled:
        # Sparse coordinates are serialized in spatial order.  Sampling
        # evenly along that order preserves coverage and is deterministic.
        selection = torch.linspace(
            0,
            raw_shape_tokens - 1,
            steps=max_shape_tokens,
            device=coords.device,
        ).round().long()
        coords = coords[selection]
        feats = feats[selection]
    key = shape_cache_key(sample, obj, resolution=resolution)
    object_center = getattr(obj, "object_center_da3", None)
    object_scale = getattr(obj, "object_space_scale", None)
    object_bounds = getattr(obj, "object_bounds_da3", None)
    if object_center is None or object_scale is None:
        raise ValueError(
            "Stage2 object has no prepared object-space frame; use "
            "Stage2Dataset before encoding a target"
        )
    metadata = {
        "cache_contract_version": SHAPE_CACHE_CONTRACT_VERSION,
        "cache_key_version": SHAPE_CACHE_KEY_VERSION,
        "scene_id": str(sample.scene_id),
        "subset": str(sample.subset),
        "object_id": str(obj.object_id),
        "mask_id": int(obj.mask_id),
        "selected_view_indices": [int(value) for value in sample.view_indices],
        "mesh_path": str(mesh_path),
        "shape_resolution": resolution,
        "flow_resolution": int(config.data.flow_resolution),
        "input_dual_grid_tokens": int(voxel_indices.shape[0]),
        "raw_shape_latent_tokens": raw_shape_tokens,
        "shape_latent_tokens": int(coords.shape[0]),
        "max_shape_tokens": max_shape_tokens,
        "shape_target_downsampled": shape_target_downsampled,
        "object_center_da3": torch.as_tensor(object_center).tolist(),
        "object_space_scale": float(object_scale),
        "object_bounds_da3": None if object_bounds is None else torch.as_tensor(object_bounds).tolist(),
        "object_center_source": str(getattr(obj, "object_center_source", "unknown")),
        "object_frame_contract": getattr(obj, "object_frame_contract", None),
        "dtt_predicted_center_da3": None
        if getattr(obj, "dtt_predicted_center_da3", None) is None
        else torch.as_tensor(obj.dtt_predicted_center_da3).tolist(),
        "coarse_aabb_frame": None if getattr(obj, "coarse_frame", None) is None else obj.coarse_frame.to_dict(),
        "object_space_extent": float(getattr(obj, "object_space_extent", 1.0)),
        "rho_s": float(obj.rho_s),
        "geometry_rebase": sample.metadata.get("geometry_rebase"),
        "coordinate_contract": sample.metadata.get("coordinate_contract"),
    }
    record = ShapeLatentRecord(coords=coords, feats=feats, key=key, metadata=metadata)
    from .geometry_loss import enabled, build_geometry_target
    if prepare_geometry_target and enabled(config, sample):
        record.geometry_target = build_geometry_target(sample, obj, config,
            surface_data=(voxel_indices, dual_vertices, intersected))
    return record


def cache_from_config(config: ExperimentConfig) -> ShapeLatentCache:
    if config.paths.shape_cache_dir is None:
        raise ValueError("resolve_paths(config) must be called before cache_from_config")
    return ShapeLatentCache(
        config.paths.shape_cache_dir,
        resolution=int(config.data.shape_resolution),
        max_tokens=int(config.data.max_shape_tokens),
    )


def get_or_encode_shape_target(
    cache: ShapeLatentCache,
    encoder: torch.nn.Module,
    sample: Any,
    obj: Any,
    config: ExperimentConfig,
    *,
    device: torch.device | str,
) -> tuple[ShapeLatentRecord, bool]:
    """Load a reusable target or construct and atomically persist it online.

    Returns ``(record, cache_hit)``.  Only a genuinely missing file triggers
    encoding; malformed existing files remain hard errors so corrupted
    supervision cannot be silently replaced during a distributed run.
    """

    try:
        return cache.load(sample, obj), True
    except FileNotFoundError:
        record = encode_shape_target(
            encoder,
            sample,
            obj,
            config,
            device=device,
        )
        cache.save(record)
        return record, False


__all__ = [
    "SHAPE_CACHE_CONTRACT_VERSION", "ShapeLatentCache", "ShapeLatentRecord",
    "cache_from_config", "encode_shape_target", "get_or_encode_shape_target",
    "import_ovoxel_for_conversion",
]
