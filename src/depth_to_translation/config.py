"""Configuration for the depth-to-translation experiment."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class DepthToTranslationConfig:
    # Data and persistent metadata.
    dataset_root: str = "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/derived_new_camera"
    output_dir: str = "/data/jizy/phys_world_outputs/depth_to_translation_v1"
    index_path: str | None = None
    scene_scan_workers: int = 16
    io_workers: int = 8
    # Optional read-only native Art foreground-v2 view analysis directory.
    art_view_analysis_cache_dir: str | None = None
    # Optional run-local normalized scene metadata, separate from view analyses.
    cache_art_scene_geometry: bool = False
    # Per-sample object geometry is independent.  These workers run the
    # CPU-side unprojection/FPS path while keeping torch intra-op work to one
    # thread per worker to avoid oversubscription across DDP ranks.
    geometry_workers: int = 4
    # VecSetX has 1024-wide attention; one or two objects per encoder batch
    # avoids allocating an object-count-scaled attention matrix.
    codvae_batch_size: int = 1
    subsets: tuple[str, ...] = ("gen", "real2sim")
    # Training-only mixture; observation/evaluation sample() stays explicit.
    front3d_probability: float = 0.25
    front3d_render_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-RENDER"
    front3d_scene_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-SCENE"
    front3d_test_room_ids: str | None = "/data2/jizy/phys_world_data_2/3D_FRONT/midi_test_room_ids.json"
    # Optional offline DA3/GT statistics for diagnostics.  Training computes
    # global depth scale/shift per sample and does not require this file.
    da3_gt_scale_stats_path: str | None = None
    calibration_scene_count: int = 5000
    # A foreground object contributes to the center objective only when its
    # selected-view DA3 cloud contains at least this many valid points.
    min_object_points: int = 1024
    min_object_scale_ratio: float = 1.0e-3
    # Legacy depth-ratio diagnostic threshold; retained for config compatibility.
    min_rho_pixels: int = 32
    # derived_new_camera's committed contract is exactly 64 cameras.  A
    # sampled bucket may use fewer, but a partial scene never enters the pool.
    min_views: int = 64
    view_buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    image_size: int = 518
    max_objects: int = 512
    points_per_object: int = 8192
    point_candidates_per_view: int = 4096
    seed: int = 20260825

    # Frozen geometry, image and latent models.
    da3_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DepthAnything3/DA3NESTED-GIANT-LARGE-1.1"
    dinov3_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DINOv3"
    vecsetx_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/VecSetX/weights/checkpoint-110.pth"
    vecsetx_point_count: int = 8192
    dino_batch_size: int = 4
    # Retained as deprecated config keys so old experiment YAML files fail
    # closed only at the model boundary, not while being inspected/migrated.
    codvae_root: str = "/home/jizy/project/phys_world/checkpoints/COD-VAE"
    codvae_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/COD-VAE/vae_m64/weights.pt"
    precision: str = "bf16"
    # Frozen DA3/DINOv3/VecSetX parameters are kept in a reduced dtype on
    # CUDA.  This is deliberately separate from the trainable model's
    # autocast precision: the optimizer still owns FP32 trainable weights.
    frozen_precision: str = "bf16"
    # Training-time activation rematerialization.  This is enabled by default
    # because the 1024-anchor object stream is intentionally wide; disabling
    # it is only useful for profiling or very small smoke tests.
    gradient_checkpointing: bool = True
    # Group independent object streams into small chunks to reduce Python/CUDA
    # launch overhead while keeping activation peaks bounded.
    internal_object_chunk_size: int = 16
    # Anchor projection and DINO feature sampling are batched across objects
    # in bounded chunks.  This is intentionally separate from the transformer
    # object chunk size because a batched grid_sample materializes a
    # [objects, views, anchors, feature] working set.
    anchor_feature_chunk_size: int = 4
    # Build the next sample on a separate CUDA stream while the current batch
    # trains.  Disable on constrained single-GPU setups if memory is tight.
    sample_prefetch: bool = False
    device: str = "auto"

    # Requested VGGT-like transformer dimensions.
    model_dim: int = 768
    model_heads: int = 12
    model_layers: int = 12
    token_dim: int = 32
    # Three leading slots (position, observation metadata, reserved) +
    # 1024 VecSetX geometry slots + 64 registers.  Object-to-object attention
    # consumes the position token plus registers.
    geometry_tokens: int = 1024
    register_tokens: int = 64
    object_tokens: int = 1091
    visual_feature_dim: int = 1024
    # Per-view DINO tensors are useful for offline diagnostics but are much
    # larger than the pooled mean/variance consumed by the default trainer.
    # Keep the compact summary path as the safe default; old checkpoints that
    # explicitly set this flag to true remain loadable.
    store_anchor_view_features: bool = False
    occlusion_tolerance: float = 0.03
    dropout: float = 0.0

    # Optimisation/evaluation.
    disable_scale_supervision: bool = True
    max_steps: int = 100000
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    eval_every: int = 1000
    checkpoint_every: int = 1000
    num_workers: int = 0
    resume: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.front3d_probability) <= 1.0:
            raise ValueError("front3d_probability must be in [0, 1]")
        self.dataset_root = str(Path(self.dataset_root).expanduser())
        self.output_dir = str(Path(self.output_dir).expanduser())
        if self.index_path is None:
            self.index_path = str(Path(self.output_dir) / "scene_index.json")
        if self.da3_gt_scale_stats_path is None:
            self.da3_gt_scale_stats_path = str(Path(self.output_dir) / "da3_gt_scale_stats_5000.json")
        if tuple(self.view_buckets) != (1, 2, 4, 8, 16):
            # The schedule is part of the experiment contract.  A caller may
            # use a prefix for a smoke test, but never an arbitrary bucket.
            allowed = (1, 2, 4, 8, 16, 32)
            if not self.view_buckets or any(v not in allowed for v in self.view_buckets):
                raise ValueError("view_buckets must be a non-empty subset of [1,2,4,8,16,32]")
        expected_tokens = 3 + int(self.geometry_tokens) + int(self.register_tokens)
        if self.object_tokens != expected_tokens:
            raise ValueError(
                f"object_tokens must equal 3 + geometry_tokens + register_tokens ({expected_tokens})"
            )
        if self.geometry_tokens != 1024 or self.register_tokens != 64:
            raise ValueError("depth-to-translation uses 1024 VecSetX slots and 64 register tokens")
        if self.model_dim <= 0 or self.model_heads <= 0 or self.model_layers <= 0:
            raise ValueError("model_dim, model_heads, and model_layers must be positive")
        if self.visual_feature_dim <= 0:
            raise ValueError("visual_feature_dim must be positive")
        if self.model_dim % self.model_heads != 0:
            raise ValueError(
                f"model_dim ({self.model_dim}) must be divisible by "
                f"model_heads ({self.model_heads})"
            )
        if self.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("precision must be fp32, bf16, or fp16")
        if self.frozen_precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("frozen_precision must be fp32, bf16, or fp16")
        if self.points_per_object < 1 or self.point_candidates_per_view < 1:
            raise ValueError("point counts must be positive")
        if self.vecsetx_point_count < 1024:
            raise ValueError("vecsetx_point_count must be at least 1024")
        if self.dino_batch_size < 1:
            raise ValueError("dino_batch_size must be positive")
        if self.occlusion_tolerance < 0.0:
            raise ValueError("occlusion_tolerance must be non-negative")
        if self.min_object_points < 1 or self.min_rho_pixels < 1 or self.min_object_scale_ratio <= 0.0:
            raise ValueError("object validity thresholds must be positive")
        if self.geometry_workers < 1 or self.codvae_batch_size < 1:
            raise ValueError("geometry_workers and codvae_batch_size must be positive")
        if self.internal_object_chunk_size < 1:
            raise ValueError("internal_object_chunk_size must be positive")
        if self.anchor_feature_chunk_size < 1:
            raise ValueError("anchor_feature_chunk_size must be positive")
        if self.calibration_scene_count < 1:
            raise ValueError("calibration_scene_count must be positive")
        if self.eval_every < 1 or self.checkpoint_every < 1:
            raise ValueError("eval_every and checkpoint_every must be positive")
        self.da3_gt_scale_stats_path = str(Path(self.da3_gt_scale_stats_path).expanduser())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DepthToTranslationConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"Unknown depth_to_translation config keys: {unknown}")
        return cls(**value)
