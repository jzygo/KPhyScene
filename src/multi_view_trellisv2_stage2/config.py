"""Configuration for the multi-view TRELLIS.2 shape-stage fine-tune."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from multi_view_trellisv2_common.scene_index import merge_staged_subsets


SHAPE_LATENT_MEAN = (
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252,
    1.518149, -0.933218, -0.732996, 2.604095, -0.118341, -2.143904,
    0.495076, -2.179512, -2.130751, -0.996944, 0.261421, -2.217463,
    1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944,
    -3.186688, 1.578665,
)
SHAPE_LATENT_STD = (
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237,
    5.020802, 5.444004, 5.226681, 5.683095, 4.831436, 5.286469,
    5.652043, 5.367606, 5.525084, 4.730578, 4.805265, 5.124013,
    5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207,
    5.347008, 5.405691,
)


@dataclass
class PathsConfig:
    front3d_render_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-RENDER"
    front3d_scene_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-SCENE"
    front3d_test_room_ids: str | None = "/data2/jizy/phys_world_data_2/3D_FRONT/midi_test_room_ids.json"
    front3d_train_room_ids: str | None = None
    staging_root: str = (
        "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/derived_new_camera"
    )
    dtt_checkpoint: str = (
        "/data/jizy/phys_world_outputs/depth_to_translation_v2/checkpoint_00012500.pt"
    )
    dino_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DINOv3"
    da3_checkpoint: str = (
        "/home/jizy/project/phys_world/checkpoints/DepthAnything3/"
        "DA3NESTED-GIANT-LARGE-1.1"
    )
    vecsetx_checkpoint: str = (
        "/home/jizy/project/phys_world/checkpoints/VecSetX/weights/checkpoint-110.pth"
    )
    trellis_root: str = "/home/jizy/project/phys_world/checkpoints/TRELLISv2"
    trellis_flow: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16"
    )
    shape_encoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/shape_enc_next_dc_f16c32_fp16"
    )
    shape_decoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/shape_dec_next_dc_f16c32_fp16"
    )
    ss_encoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
    )
    ss_decoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
    )
    output_dir: str = "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage2"
    # Optional online reuse store; None resolves below output_dir.  It never
    # needs to be populated before training starts.
    shape_cache_dir: str | None = None
    # Reuse joint-decoder view analyses without writing to that cache.
    art_view_analysis_cache_dir: str | None = (
        "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage2_joint_decoder/"
        "cache/view_analysis"
    )


@dataclass
class DataConfig:
    # Keep Stage1's DTT-centred local frame through both SLat stages.
    front3d_probability: float = 0.25
    subsets: list[str] = field(default_factory=lambda: ["process"])
    view_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    image_size: int = 512
    scene_index: str | None = None
    max_objects: int = 64
    points_per_view: int = 4096
    mesh_points: int = 32768
    voxel_resolution: int = 64
    latent_resolution: int = 16
    local_partial_bound: float = 0.33
    local_clip_bound: float = 0.5
    min_points: int = 32
    workers: int = 4
    depth_source: str = "da3"
    # Shared Stage1 reader bounds DA3's per-frame depth heads with this value.
    da3_head_chunk_size: int = 2
    depth_noise_std: float = 0.0
    # Stage-2-specific contracts.  512 O-Voxels become 32^3 SLat coords
    # after the four official SparseSpatial2Channel(2) encoder blocks.
    shape_resolution: int = 512
    flow_resolution: int = 32
    max_shape_tokens: int = 8192
    mesh_clip_epsilon: float = 1.0e-5
    sparse_conv_backend: str = "spconv"
    sparse_attention_backend: str = "flash_attn"

    def __post_init__(self) -> None:
        if not self.subsets or len(set(self.subsets)) != len(self.subsets):
            raise ValueError("subsets must be nonempty and unique")
        self.subsets = merge_staged_subsets(self.subsets)
        if set(self.subsets) - {"process", "art"}:
            raise ValueError("data.subsets must contain process and/or art")
        if int(self.da3_head_chunk_size) < 1:
            raise ValueError("da3_head_chunk_size must be positive")
        if not 0.0 <= float(self.front3d_probability) <= 1.0:
            raise ValueError("front3d_probability must be in [0, 1]")


@dataclass
class ModelConfig:
    # Disabled by default; exact GT geometry supervision through frozen VAE.
    gap_loss_weight: float = 0.0
    surface_loss_weight: float = 0.0
    geometry_loss_every: int = 1
    geometry_max_t: float = 0.5
    geometry_max_cells: int = 131072
    gap_band_voxels: int = 8
    gap_surface_guard_voxels: int = 1
    flow_sigma_min: float = 1.0e-5
    dino_feature_dim: int = 1024
    dino_aggregate_dim: int = 128
    dino_mlp_hidden: int = 256
    grid_size: int = 32
    condition_dim: int = 1024
    denoise_steps: int = 12
    guidance_strength: float = 7.5
    guidance_rescale: float = 0.5
    guidance_interval: list[float] = field(default_factory=lambda: [0.6, 1.0])
    rescale_t: float = 3.0
    p_uncond: float = 0.1
    gradient_checkpointing: bool = True
    shape_latent_mean: list[float] = field(
        default_factory=lambda: list(SHAPE_LATENT_MEAN)
    )
    shape_latent_std: list[float] = field(
        default_factory=lambda: list(SHAPE_LATENT_STD)
    )


@dataclass
class TrainConfig:
    seed: int = 20260901
    max_steps: int = 100000
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    warmup_steps: int = 500
    gradient_clip: float = 1.0
    precision: str = "bf16"
    device: str = "auto"
    eval_front3d_probability: float = 0.5
    eval_every: int = 1000
    save_every: int = 1000
    log_every: int = 10
    maintenance_timeout_seconds: float = 7200.0
    resume: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.eval_front3d_probability) <= 1.0:
            raise ValueError("eval_front3d_probability must be in [0, 1]")


@dataclass
class ExperimentConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(cls: type, value: Mapping[str, Any] | None):
    value = dict(value or {})
    allowed = set(getattr(cls, "__dataclass_fields__", {}))
    return cls(**{key: item for key, item in value.items() if key in allowed})


def config_from_dict(value: Mapping[str, Any] | None) -> ExperimentConfig:
    value = dict(value or {})
    config = ExperimentConfig(
        paths=_merge(PathsConfig, value.get("paths")),
        data=_merge(DataConfig, value.get("data")),
        model=_merge(ModelConfig, value.get("model")),
        train=_merge(TrainConfig, value.get("train")),
    )
    if min(config.model.gap_loss_weight, config.model.surface_loss_weight) < 0:
        raise ValueError("geometry loss weights must be nonnegative")
    if not 0 < config.model.geometry_max_t <= 1 or config.model.geometry_loss_every < 1:
        raise ValueError("geometry_max_t must be in (0,1] and geometry_loss_every positive")
    if config.model.gap_band_voxels < 1 or config.model.gap_surface_guard_voxels < 1:
        raise ValueError("gap band and surface guard must each cover at least one voxel")
    if len(config.model.shape_latent_mean) != 32 or len(config.model.shape_latent_std) != 32:
        raise ValueError("shape latent normalization must contain exactly 32 channels")
    if config.data.shape_resolution // 16 != config.data.flow_resolution:
        raise ValueError(
            "shape_resolution must be 16 times flow_resolution for the official encoder"
        )
    if config.model.grid_size != config.data.flow_resolution:
        raise ValueError("model.grid_size must equal data.flow_resolution")
    if config.data.depth_source not in {"gt", "da3"}:
        raise ValueError("data.depth_source must be gt or da3")
    if config.data.local_clip_bound != 0.5 or config.data.mesh_clip_epsilon != 1e-5:
        raise ValueError("Stage1 local targets require local_clip_bound=0.5 and mesh_clip_epsilon=1e-5")
    if not 0 < config.data.local_partial_bound <= config.data.local_clip_bound:
        raise ValueError("require 0 < local_partial_bound <= local_clip_bound")
    return config


def load_config(path: str | Path) -> ExperimentConfig:
    payload = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise TypeError("configuration root must be a mapping")
    return config_from_dict(payload)


def resolve_paths(config: ExperimentConfig) -> ExperimentConfig:
    for name in (
        "front3d_render_root", "front3d_scene_root",
        "staging_root", "dtt_checkpoint", "dino_checkpoint", "da3_checkpoint",
        "vecsetx_checkpoint", "trellis_root", "trellis_flow", "shape_encoder",
        "shape_decoder", "ss_encoder", "ss_decoder", "output_dir",
    ):
        setattr(config.paths, name, str(Path(getattr(config.paths, name)).expanduser()))
    for name in ("front3d_train_room_ids", "front3d_test_room_ids"):
        path = getattr(config.paths, name)
        if path:
            setattr(config.paths, name, str(Path(path).expanduser()))
    if config.paths.shape_cache_dir is None:
        config.paths.shape_cache_dir = str(
            Path(config.paths.output_dir) / "dtt_cache" / "stage2_shape_latents"
        )
    else:
        config.paths.shape_cache_dir = str(Path(config.paths.shape_cache_dir).expanduser())
    if config.data.scene_index:
        config.data.scene_index = str(Path(config.data.scene_index).expanduser())
    if config.paths.art_view_analysis_cache_dir is not None:
        config.paths.art_view_analysis_cache_dir = str(
            Path(config.paths.art_view_analysis_cache_dir).expanduser()
        )
    return config


__all__ = [
    "DataConfig", "ExperimentConfig", "ModelConfig", "PathsConfig",
    "SHAPE_LATENT_MEAN", "SHAPE_LATENT_STD", "TrainConfig",
    "config_from_dict", "load_config", "resolve_paths",
]
