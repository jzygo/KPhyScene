"""On-demand shape + PBR SLat targets using the official TRELLIS.2 VAEs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from multi_view_trellisv2_stage2.coarse_geometry import STAGE1_LOCAL_FRAME_CONTRACT
from multi_view_trellisv2_stage2.shape_cache import (
    ShapeLatentCache,
    ShapeLatentRecord,
    encode_shape_target,
    import_ovoxel_for_conversion,
)

from .config import ExperimentConfig
from .coordinates import local_textured_scene
from multi_view_trellisv2_common.material_contract import SOURCE_PBR_POLICY, recorded_material_policy


# v5 encodes the recovered material target in the unchanged Stage1 local frame.
TEXTURE_CACHE_CONTRACT_VERSION = 5
SHAPE_FRAME_CONTRACT = STAGE1_LOCAL_FRAME_CONTRACT


class Stage3ShapeLatentCache(ShapeLatentCache):
    """Reuse targets only when the actual Stage1 local frame is unchanged."""

    def __init__(self, *args, epsilon: float = 1e-5, **kwargs):
        super().__init__(*args, **kwargs)
        self.epsilon = float(epsilon)

    def key(self, sample: Any, obj: Any) -> str:
        record = obj.record
        path = Path(record["model"]["path"])
        stat = path.stat()
        pose = record.get("world_from_canonical_model_dataset_z_up")
        if pose is None:
            pose = record.get("world_from_model")
        payload = {
            "contract": SHAPE_FRAME_CONTRACT,
            "geometry_rebase": sample.metadata.get("geometry_rebase"),
            "asset": [str(path), stat.st_size, stat.st_mtime_ns],
            "material_asset": record.get("material_recovery", {}).get("key"),
            "subset": sample.subset,
            "coordinate_system": sample.scene.get("coordinate_system", sample.scene.get("scene", {}).get("coordinate_system")),
            "units": sample.metadata.get("scene_units_in_meters", 1.0),
            "pose": pose,
            "first_from_world": np.asarray(sample.first_from_world).tolist(),
            "center": torch.as_tensor(obj.object_center_da3).tolist(),
            "scale": float(obj.object_space_scale),
            "resolution": self.resolution,
            "max_tokens": self.max_tokens,
            "epsilon": self.epsilon,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def material_policy(sample: Any) -> str:
    recovery = sample.scene.get("material_recovery")
    return recovery["policy"] if recovery else recorded_material_policy(sample.scene)


def material_cache_identity(sample: Any, obj: Any) -> str:
    policy = material_policy(sample)
    return json.dumps({
        "policy": policy,
        "category": str(obj.record.get("category", "unknown")) if policy != SOURCE_PBR_POLICY else None,
        "asset": obj.record.get("material_recovery", {}).get("key"),
    }, sort_keys=True)


@dataclass
class TextureLatentRecord:
    coords: torch.Tensor
    shape_feats: torch.Tensor
    texture_feats: torch.Tensor
    key: str
    metadata: dict[str, Any]

    @property
    def tokens(self) -> int:
        return int(self.coords.shape[0])


class TextureLatentCache:
    def __init__(self, root: str | Path, *, resolution: int, max_tokens: int) -> None:
        self.root = Path(root).expanduser()
        self.resolution = int(resolution)
        self.flow_resolution = self.resolution // 16
        self.max_tokens = int(max_tokens)

    @staticmethod
    def key(shape_key: str, material_identity: str = "") -> str:
        return hashlib.sha256(
            f"stage3-texture-v{TEXTURE_CACHE_CONTRACT_VERSION}:{shape_key}:{material_identity}".encode()
        ).hexdigest()

    def path_for_key(self, key: str) -> Path:
        return self.root / f"texture_{self.resolution}" / key[:2] / f"{key}.npz"

    def load(self, shape_key: str, material_identity: str = "") -> TextureLatentRecord:
        key = self.key(shape_key, material_identity)
        path = self.path_for_key(key)
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as pack:
            coords = np.asarray(pack["coords"], dtype=np.int32)
            shape = np.asarray(pack["shape_feats"], dtype=np.float32)
            texture = np.asarray(pack["texture_feats"], dtype=np.float32)
            metadata = json.loads(str(np.asarray(pack["metadata_json"]).item()))
        if int(metadata.get("cache_contract_version", 0)) != TEXTURE_CACHE_CONTRACT_VERSION:
            raise FileNotFoundError(f"stale stage3 target cache: {path}")
        self._validate(coords, shape, texture, path)
        return TextureLatentRecord(
            coords=torch.from_numpy(coords.copy()),
            shape_feats=torch.from_numpy(shape.copy()),
            texture_feats=torch.from_numpy(texture.copy()),
            key=key,
            metadata=metadata,
        )

    def _validate(
        self,
        coords: np.ndarray,
        shape: np.ndarray,
        texture: np.ndarray,
        path: Path,
    ) -> None:
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"invalid stage3 coords in {path}: {coords.shape}")
        if shape.shape != (len(coords), 32) or texture.shape != (len(coords), 32):
            raise ValueError(f"invalid stage3 features in {path}: {shape.shape}, {texture.shape}")
        if not len(coords) or len(coords) > self.max_tokens:
            raise ValueError(f"invalid stage3 token count in {path}: {len(coords)}")
        if np.any(coords < 0) or np.any(coords >= self.flow_resolution):
            raise ValueError(f"stage3 coords outside [0,{self.flow_resolution}) in {path}")
        if not np.isfinite(shape).all() or not np.isfinite(texture).all():
            raise ValueError(f"non-finite stage3 target in {path}")

    def save(self, record: TextureLatentRecord) -> Path:
        path = self.path_for_key(record.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        coords = record.coords.detach().cpu().numpy().astype(np.uint8, copy=False)
        shape = record.shape_feats.detach().cpu().numpy().astype(np.float32, copy=False)
        texture = record.texture_feats.detach().cpu().numpy().astype(np.float32, copy=False)
        self._validate(coords, shape, texture, path)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                coords=coords,
                shape_feats=shape,
                texture_feats=texture,
                metadata_json=np.asarray(json.dumps(record.metadata, ensure_ascii=False, sort_keys=True)),
            )
        os.replace(temporary, path)
        return path


def _align_texture_to_shape(
    shape: ShapeLatentRecord,
    texture_coords: torch.Tensor,
    texture_feats: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    """Apply the official equal-coordinate contract, allowing only reordering."""

    shape_coords = shape.coords.cpu().to(torch.int32)
    texture_coords = texture_coords.cpu().to(torch.int32)
    texture_feats = texture_feats.cpu().float()
    if torch.equal(shape_coords, texture_coords):
        return texture_feats, "exact"
    if len(shape_coords) != len(texture_coords):
        raise ValueError("shape and PBR targets must have the same sparse support")
    lookup = {tuple(map(int, coord)): index for index, coord in enumerate(texture_coords.tolist())}
    try:
        selection = torch.tensor(
            [lookup[tuple(map(int, coord))] for coord in shape_coords.tolist()],
            dtype=torch.long,
        )
    except KeyError as exc:
        raise ValueError(
            "official stage3 contract failed: a shape latent coordinate is absent "
            "from the PBR latent"
        ) from exc
    return texture_feats[selection], "reordered"


@torch.inference_mode()
def encode_texture_target(
    texture_encoder: torch.nn.Module,
    shape: ShapeLatentRecord,
    sample: Any,
    obj: Any,
    config: ExperimentConfig,
    *,
    device: torch.device | str,
) -> TextureLatentRecord:
    """Voxelize local PBR attributes and encode them exactly like official data prep."""

    o_voxel = import_ovoxel_for_conversion()
    scene, mesh_path = local_textured_scene(
        sample, obj, epsilon=float(config.data.mesh_clip_epsilon)
    )
    coords, attrs = o_voxel.convert.textured_mesh_to_volumetric_attr(
        scene,
        grid_size=int(config.data.shape_resolution),
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        mip_level_offset=0,
        verbose=False,
        timing=False,
    )
    values = torch.cat(
        [attrs[name] for name in ("base_color", "metallic", "roughness", "alpha")],
        dim=-1,
    ).float().div(255.0).mul(2.0).sub(1.0)
    from trellis2.modules import sparse as sp

    coords4 = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1).to(
        device=device, dtype=torch.int32
    )
    voxels = sp.SparseTensor(values.to(device=device), coords4)
    latent = texture_encoder(voxels, sample_posterior=False)
    raw_texture_tokens = int(latent.coords.shape[0])
    texture_feats, alignment = _align_texture_to_shape(
        shape,
        latent.coords[:, 1:].detach(),
        latent.feats.detach(),
    )
    identity = material_cache_identity(sample, obj)
    key = TextureLatentCache.key(shape.key, identity)
    metadata = {
        "cache_contract_version": TEXTURE_CACHE_CONTRACT_VERSION,
        "scene_id": str(sample.scene_id),
        "subset": str(sample.subset),
        "object_id": str(obj.object_id),
        "mask_id": int(obj.mask_id),
        "encoded_with_view_indices": [int(value) for value in sample.view_indices],
        "target_frame_contract": SHAPE_FRAME_CONTRACT,
        "geometry_rebase": sample.metadata.get("geometry_rebase"),
        "coordinate_gauge": sample.metadata.get("coordinate_gauge"),
        "first_from_world": np.asarray(sample.first_from_world).tolist(),
        "mesh_path": str(mesh_path),
        "shape_cache_key": shape.key,
        "shape_resolution": int(config.data.shape_resolution),
        "flow_resolution": int(config.data.flow_resolution),
        "material_policy": material_policy(sample),
        "material_provenance": obj.record.get("material_recovery", {}).get("provenance"),
        "material_cache_identity": identity,
        "base_color_encoding": "srgb_texture_with_linear_gltf_factor_baked_v1",
        "unrepresented_channels": sample.scene["material_recovery"].get("unrepresented_channels", [])
            if sample.scene.get("material_recovery") else ["emission", "normal_map", "procedural_bump"],
        "pbr_attrs": ["base_color", "metallic", "roughness", "alpha"],
        "input_pbr_voxel_tokens": int(coords.shape[0]),
        "raw_texture_latent_tokens": raw_texture_tokens,
        "texture_latent_tokens": int(shape.tokens),
        "coordinate_alignment": alignment,
        "coordinate_contract": sample.metadata.get("coordinate_contract"),
        "object_center_da3": torch.as_tensor(obj.object_center_da3).tolist(),
        "object_space_scale": float(obj.object_space_scale),
    }
    return TextureLatentRecord(
        coords=shape.coords.cpu().to(torch.int32),
        shape_feats=shape.feats.cpu().float(),
        texture_feats=texture_feats,
        key=key,
        metadata=metadata,
    )


@dataclass
class TargetCaches:
    shape: Stage3ShapeLatentCache
    texture: TextureLatentCache


def caches_from_config(config: ExperimentConfig) -> TargetCaches:
    if config.paths.shape_cache_dir is None or config.paths.texture_cache_dir is None:
        raise ValueError("resolve_paths(config) must be called before caches_from_config")
    return TargetCaches(
        shape=Stage3ShapeLatentCache(
            config.paths.shape_cache_dir,
            resolution=int(config.data.shape_resolution),
            max_tokens=int(config.data.max_shape_tokens),
            epsilon=float(config.data.mesh_clip_epsilon),
        ),
        texture=TextureLatentCache(
            config.paths.texture_cache_dir,
            resolution=int(config.data.shape_resolution),
            max_tokens=int(config.data.max_shape_tokens),
        ),
    )


def get_or_encode_texture_target(
    caches: TargetCaches,
    shape_encoder: torch.nn.Module,
    texture_encoder: torch.nn.Module,
    sample: Any,
    obj: Any,
    config: ExperimentConfig,
    *,
    device: torch.device | str,
) -> tuple[TextureLatentRecord, bool, bool]:
    """Compute both targets online without reading or saving latent caches."""
    shape_key = caches.shape.key(sample, obj)
    # Stage3 needs only the teacher shape latent, not Stage2's auxiliary
    # surface/gap labels (nor their Stage2-only configuration fields).
    shape = encode_shape_target(shape_encoder, sample, obj, config, device=device,
                                prepare_geometry_target=False)
    if shape.metadata["shape_target_downsampled"]:
        raise ValueError("stage3 target exceeds max_shape_tokens; increase the limit instead of truncating supervision")
    shape.key = shape_key
    shape.metadata.update({
        "stage3_frame_contract": SHAPE_FRAME_CONTRACT,
        "geometry_rebase": sample.metadata.get("geometry_rebase"),
        "coordinate_gauge": sample.metadata.get("coordinate_gauge"),
        "first_from_world": np.asarray(sample.first_from_world).tolist(),
        "object_space_extent": float(getattr(obj, "object_space_extent", 1.0)),
        "encoded_with_view_indices": [int(value) for value in sample.view_indices],
    })
    record = encode_texture_target(texture_encoder, shape, sample, obj, config, device=device)
    return record, False, False


__all__ = [
    "TEXTURE_CACHE_CONTRACT_VERSION", "Stage3ShapeLatentCache", "TargetCaches", "TextureLatentCache",
    "TextureLatentRecord", "caches_from_config", "encode_texture_target",
    "get_or_encode_texture_target",
]
