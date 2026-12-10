"""Configuration for TRELLIS.2 stage3 (shape-conditioned texture flow)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from multi_view_trellisv2_stage2.config import (
    SHAPE_LATENT_MEAN,
    SHAPE_LATENT_STD,
)


TEXTURE_LATENT_MEAN = (
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364,
    0.439898, -0.928075, 0.029398, -0.339596, -0.869527, 1.038479,
    -0.972385, 0.126042, -1.129303, 0.455149, -1.209521, 2.069067,
    0.544735, 2.569128, -0.323407, 2.293000, -1.925608, -1.217717,
    1.213905, 0.971588, -0.023631, 0.106750, 2.021786, 0.250524,
    -0.662387, -0.768862,
)
TEXTURE_LATENT_STD = (
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316,
    2.144656, 2.911822, 2.969419, 2.501689, 2.154811, 3.163343,
    2.621215, 2.381943, 3.186697, 3.021588, 2.295916, 3.234985,
    3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999,
    2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849,
    2.786195, 2.775190,
)


def parse_gpu_ids(value: str) -> list[str]:
    """Parse physical GPU indices without accepting empty or duplicate entries."""
    ids = str(value).split(",")
    if any(not item.strip().isascii() or not item.strip().isdecimal() for item in ids):
        raise ValueError("GPU IDs must be comma-separated nonnegative integers, e.g. 0,1")
    ids = [str(int(item.strip())) for item in ids]
    if len(ids) != len(set(ids)):
        raise ValueError("GPU IDs must not contain duplicates")
    return ids


def training_subsets(values: Iterable[str]) -> tuple[str, ...]:
    """Keep online and prepared Stage3 sampling on the same supported sources."""
    subsets = tuple("process" if value == "gen" else value for value in values)
    if (not subsets or len(set(subsets)) != len(subsets)
            or set(subsets) - {"process", "art"}):
        raise ValueError("Stage3 data.subsets must contain unique process and/or art entries")
    return subsets


def requires_blender_rgb(config) -> bool:
    """Native ArticulateRoom and 3DFRONT provide their own RGB."""
    return (not config.data.use_pre_rendered_rgb
            and config.data.front3d_probability < 1.0 and "process" in config.data.subsets)


@dataclass
class PathsConfig:
    front3d_render_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-RENDER"
    front3d_scene_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-SCENE"
    front3d_test_room_ids: str | None = "/data2/jizy/phys_world_data_2/3D_FRONT/midi_test_room_ids.json"
    front3d_train_room_ids: str | None = None
    staging_root: str = "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/derived_new_camera"
    dtt_checkpoint: str = "/data/jizy/phys_world_outputs/depth_to_translation_v2_gen/checkpoint_00053000.pt"
    da3_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DepthAnything3/DA3NESTED-GIANT-LARGE-1.1"
    vecsetx_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/VecSetX/weights/checkpoint-110.pth"
    dino_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DINOv3"
    trellis_root: str = "/home/jizy/project/phys_world/checkpoints/TRELLISv2"
    trellis_flow: str | None = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16"
    )
    shape_encoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/shape_enc_next_dc_f16c32_fp16"
    )
    shape_decoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/shape_dec_next_dc_f16c32_fp16"
    )
    texture_encoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/tex_enc_next_dc_f16c32_fp16"
    )
    texture_decoder: str = (
        "/home/jizy/project/phys_world/checkpoints/TRELLISv2/weights/"
        "TRELLISv2-4B/ckpts/tex_dec_next_dc_f16c32_fp16"
    )
    output_dir: str = "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage3"
    shape_cache_dir: str | None = None
    texture_cache_dir: str | None = None
    data_cache_dir: str | None = None


@dataclass
class DataConfig:
    front3d_probability: float = 0.0
    subsets: list[str] = field(default_factory=lambda: ["process"])
    view_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    image_size: int = 512
    scene_index: str | None = None
    max_objects: int = 64
    points_per_view: int = 4096
    mesh_points: int = 32768
    voxel_resolution: int = 64
    local_partial_bound: float = 0.33
    local_clip_bound: float = 0.5
    min_points: int = 32
    depth_source: str = "da3"
    depth_noise_std: float = 0.0
    use_pre_rendered_rgb: bool = False
    workers: int = 4
    shape_resolution: int = 512
    flow_resolution: int = 32
    max_shape_tokens: int = 32768
    eval_max_objects: int = 4
    mesh_clip_epsilon: float = 1.0e-5
    sparse_conv_backend: str = "spconv"
    sparse_attention_backend: str = "flash_attn"
    min_mask_pixels: int = 4
    min_view_relative_area: float = 0.05
    min_component_relative_area: float = 0.02
    anchor_pool: int = 3

    def __post_init__(self) -> None:
        self.subsets = list(training_subsets(self.subsets))
        if not 0.0 <= float(self.front3d_probability) <= 1.0:
            raise ValueError("front3d_probability must be in [0, 1]")
        if self.local_clip_bound != 0.5 or self.mesh_clip_epsilon != 1.0e-5:
            raise ValueError("stage3 targets require local_clip_bound=0.5 and mesh_clip_epsilon=1e-5")


@dataclass
class ModelConfig:
    flow_sigma_min: float = 1.0e-5
    dino_feature_dim: int = 1024
    condition_dim: int = 1024
    denoise_steps: int = 12
    guidance_strength: float = 1.0
    guidance_rescale: float = 0.0
    guidance_interval: list[float] = field(default_factory=lambda: [0.6, 0.9])
    rescale_t: float = 3.0
    p_uncond: float = 0.1
    gradient_checkpointing: bool = True
    shape_latent_mean: list[float] = field(default_factory=lambda: list(SHAPE_LATENT_MEAN))
    shape_latent_std: list[float] = field(default_factory=lambda: list(SHAPE_LATENT_STD))
    texture_latent_mean: list[float] = field(default_factory=lambda: list(TEXTURE_LATENT_MEAN))
    texture_latent_std: list[float] = field(default_factory=lambda: list(TEXTURE_LATENT_STD))


@dataclass
class TrainConfig:
    seed: int = 93
    max_steps: int = 100000
    learning_rate: float = 5.0e-6
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    warmup_steps: int = 500
    gradient_clip: float = 1.0
    precision: str = "bf16"
    device: str = "auto"
    eval_every: int = 500
    save_every: int = 500
    log_every: int = 1
    resume: str | None = None


@dataclass
class RenderConfig:
    blender_executable: str = "/home/jizy/tool/blender/blender"
    gpu_devices: str | None = None
    samples: int = 16
    backend: str = "cycles"
    threads: int = 8
    timeout_seconds: float = 600.0


@dataclass
class PreparationConfig:
    """Frozen data preparation, optionally on a separate physical GPU pool."""

    gpu_devices: str | None = None
    prefetch_steps: int = 2
    cache_dir: str | None = None
    keep_cache: bool = False
    temporary_dir: str | None = None
    timeout_seconds: float = 1800.0
    worker_threads: int = 4

    def __post_init__(self) -> None:
        if self.gpu_devices is not None:
            self.gpu_devices = ",".join(parse_gpu_ids(self.gpu_devices))
        if not isinstance(self.prefetch_steps, int) or self.prefetch_steps < 1:
            raise ValueError("preparation.prefetch_steps must be a positive integer")
        if not isinstance(self.worker_threads, int) or self.worker_threads < 1:
            raise ValueError("preparation.worker_threads must be a positive integer")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("preparation.timeout_seconds must be finite and positive")


@dataclass
class ExperimentConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    preparation: PreparationConfig = field(default_factory=PreparationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(cls: type, value: Mapping[str, Any] | None):
    fields = set(getattr(cls, "__dataclass_fields__", {}))
    return cls(**{key: item for key, item in dict(value or {}).items() if key in fields})


def config_from_dict(value: Mapping[str, Any] | None) -> ExperimentConfig:
    value = dict(value or {})
    config = ExperimentConfig(
        paths=_merge(PathsConfig, value.get("paths")),
        data=_merge(DataConfig, value.get("data")),
        model=_merge(ModelConfig, value.get("model")),
        train=_merge(TrainConfig, value.get("train")),
        render=_merge(RenderConfig, value.get("render")),
        preparation=_merge(PreparationConfig, value.get("preparation")),
    )
    for name in ("shape_latent_mean", "shape_latent_std", "texture_latent_mean", "texture_latent_std"):
        if len(getattr(config.model, name)) != 32:
            raise ValueError(f"model.{name} must contain exactly 32 values")
    if config.data.shape_resolution // 16 != config.data.flow_resolution:
        raise ValueError("shape_resolution must be 16 times flow_resolution")
    return config


def load_config(path: str | Path) -> ExperimentConfig:
    payload = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise TypeError("configuration root must be a mapping")
    return config_from_dict(payload)


def resolve_paths(config: ExperimentConfig) -> ExperimentConfig:
    for name in (
        "front3d_render_root", "front3d_scene_root",
        "staging_root", "dtt_checkpoint", "da3_checkpoint", "vecsetx_checkpoint",
        "dino_checkpoint", "trellis_root", "shape_encoder",
        "shape_decoder", "texture_encoder", "texture_decoder", "output_dir",
    ):
        setattr(config.paths, name, str(Path(getattr(config.paths, name)).expanduser()))
    for name in ("front3d_train_room_ids", "front3d_test_room_ids"):
        path = getattr(config.paths, name)
        if path:
            setattr(config.paths, name, str(Path(path).expanduser()))
    if config.paths.trellis_flow is not None:
        config.paths.trellis_flow = str(Path(config.paths.trellis_flow).expanduser())
    cache_root = Path(config.paths.data_cache_dir).expanduser() if config.paths.data_cache_dir \
        else Path(config.paths.output_dir) / "cache" / "stage3_v1"
    config.paths.data_cache_dir = str(cache_root)
    config.paths.shape_cache_dir = str(Path(config.paths.shape_cache_dir).expanduser()) \
        if config.paths.shape_cache_dir else str(cache_root / "shape_latents")
    config.paths.texture_cache_dir = str(Path(config.paths.texture_cache_dir).expanduser()) \
        if config.paths.texture_cache_dir else str(cache_root / "texture_latents")
    config.preparation.cache_dir = str(Path(config.preparation.cache_dir).expanduser()) \
        if config.preparation.cache_dir else str(cache_root / "prepared_batches")
    config.preparation.keep_cache = False
    config.preparation.temporary_dir = str(Path(config.preparation.temporary_dir).expanduser()) \
        if config.preparation.temporary_dir else str(Path(config.paths.output_dir) / "cache_temp")
    if config.data.scene_index:
        config.data.scene_index = str(Path(config.data.scene_index).expanduser())
    return config


__all__ = [
    "DataConfig", "ExperimentConfig", "ModelConfig", "PathsConfig", "TrainConfig", "RenderConfig", "PreparationConfig",
    "TEXTURE_LATENT_MEAN", "TEXTURE_LATENT_STD", "config_from_dict",
    "load_config", "resolve_paths",
]
