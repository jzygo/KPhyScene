"""Configuration for the partial-geometry TRELLIS.2 stage-1 experiment.

The defaults intentionally point at the locally prepared data and checkpoints
used by this project.  The module is dependency-light so it can also be used
by small CPU tests which only exercise the coordinate contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from multi_view_trellisv2_common.scene_index import merge_staged_subsets


@dataclass
class PathsConfig:
    front3d_render_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-RENDER"
    front3d_scene_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-SCENE"
    front3d_test_room_ids: str | None = "/data2/jizy/phys_world_data_2/3D_FRONT/midi_test_room_ids.json"
    front3d_train_room_ids: str | None = None
    staging_root: str = (
        "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/"
        "derived_new_camera"
    )
    # Existing foreground-v2 analyses are consumed read-only; misses stay online.
    art_view_analysis_cache_dir: str | None = None
    dtt_checkpoint: str = (
        "/data/jizy/phys_world_outputs/depth_to_translation_v2/"
        "checkpoint_00012500.pt"
    )
    dino_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DINOv3"
    da3_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DepthAnything3/DA3NESTED-GIANT-LARGE-1.1"
    vecsetx_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/VecSetX/weights/checkpoint-110.pth"
    trellis_root: str = "/home/jizy/project/phys_world/checkpoints/TRELLISv2"
    trellis_flow: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16"
    )
    trellis_encoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
    )
    trellis_decoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLIS-image-large/ckpts/"
        "ss_dec_conv3d_16l8_fp16"
    )
    output_dir: str = (
        "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage1_new"
    )


@dataclass
class DataConfig:
    front3d_probability: float = 0.25
    subsets: list[str] = field(default_factory=lambda: ["process"])
    view_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    # TRELLIS.2 DINOv3-L/16 encodes a 512x512 centered object crop into a
    # 32x32 patch map.
    image_size: int = 512
    scene_index: str | None = None
    max_objects: int = 64
    points_per_view: int = 4096
    mesh_points: int = 32768
    voxel_resolution: int = 64
    latent_resolution: int = 16
    local_partial_bound: float = 0.4
    local_clip_bound: float = 0.5
    min_points: int = 32
    workers: int = 4
    # Persist static Art poses, exact bounds and GLB paths in this run's dtt_cache.
    cache_art_scene_geometry: bool = True
    # gt uses noisy GT depth. da3 uses DA3 depth with GT cameras.
    depth_source: str = "gt"
    # Bound only the per-frame depth heads; all views still share the backbone.
    da3_head_chunk_size: int = 2
    # Additive camera-Z depth noise in metres; camera poses stay exact.
    depth_noise_std: float = 0.005
    # Camera-Z clearance in scene length units, plus a voxel-size allowance.
    free_space_margin: float = 0.1

    def __post_init__(self) -> None:
        if not self.subsets or len(set(self.subsets)) != len(self.subsets):
            raise ValueError("subsets must be nonempty and unique")
        self.subsets = merge_staged_subsets(self.subsets)
        if set(self.subsets) - {"process", "art"}:
            raise ValueError("data.subsets must contain process and/or art")
        if self.depth_source not in {"gt", "da3"}:
            raise ValueError("depth_source must be gt or da3")
        if int(self.da3_head_chunk_size) < 1:
            raise ValueError("da3_head_chunk_size must be positive")
        for name in ("depth_noise_std", "free_space_margin"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0.0 <= float(self.front3d_probability) <= 1.0:
            raise ValueError("front3d_probability must be in [0, 1]")


@dataclass
class ModelConfig:
    source_partial_weight: float = 0.8
    flow_sigma_min: float = 1.0e-5
    dino_feature_dim: int = 1024
    dino_aggregate_dim: int = 128
    dino_mlp_hidden: int = 256
    grid_size: int = 16
    condition_dim: int = 1024
    denoise_steps: int = 50
    gradient_checkpointing: bool = True


@dataclass
class TrainConfig:
    seed: int = 20260828
    max_steps: int = 100000
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    gradient_clip: float = 1.0
    precision: str = "bf16"
    device: str = "auto"
    eval_front3d_probability: float = 0.5
    eval_every: int = 1000
    save_every: int = 1000
    log_every: int = 10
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


def _merge_dataclass(cls: type, value: Mapping[str, Any] | None):
    value = dict(value or {})
    allowed = set(getattr(cls, "__dataclass_fields__", {}))
    # Keep configuration forgiving: old experiment YAMLs often contain extra
    # bookkeeping keys.  Only fields understood by this runner are consumed.
    return cls(**{key: item for key, item in value.items() if key in allowed})


def config_from_dict(value: Mapping[str, Any] | None) -> ExperimentConfig:
    value = dict(value or {})
    return ExperimentConfig(
        paths=_merge_dataclass(PathsConfig, value.get("paths")),
        data=_merge_dataclass(DataConfig, value.get("data")),
        model=_merge_dataclass(ModelConfig, value.get("model")),
        train=_merge_dataclass(TrainConfig, value.get("train")),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    payload = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise TypeError("configuration root must be a mapping")
    return config_from_dict(payload)


def resolve_paths(config: ExperimentConfig) -> ExperimentConfig:
    """Expand user paths without requiring that heavyweight files exist yet."""

    for name in (
        "front3d_render_root",
        "front3d_scene_root",
        "staging_root",
        "dtt_checkpoint",
        "dino_checkpoint",
        "da3_checkpoint",
        "vecsetx_checkpoint",
        "trellis_root",
        "trellis_flow",
        "trellis_encoder",
        "trellis_decoder",
        "output_dir",
    ):
        value = Path(getattr(config.paths, name)).expanduser()
        setattr(config.paths, name, str(value))
    if config.data.scene_index:
        config.data.scene_index = str(Path(config.data.scene_index).expanduser())
    for name in ("front3d_train_room_ids", "front3d_test_room_ids"):
        path = getattr(config.paths, name)
        if path:
            setattr(config.paths, name, str(Path(path).expanduser()))
    if config.paths.art_view_analysis_cache_dir is not None:
        config.paths.art_view_analysis_cache_dir = str(
            Path(config.paths.art_view_analysis_cache_dir).expanduser()
        )
    return config


__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "PathsConfig",
    "TrainConfig",
    "config_from_dict",
    "load_config",
    "resolve_paths",
]
