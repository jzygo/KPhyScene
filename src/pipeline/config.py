"""Configuration loading for the end-to-end inference pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


SUPPORTED_SUBSETS = ("3DFRONT", "process", "art")


@dataclass
class PathsConfig:
    dataset_root: str = (
        "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/"
        "derived_new_camera"
    )
    output_dir: str = ""
    dtt_checkpoint: str = (
        "/data/jizy/phys_world_outputs/depth_to_translation_v2/"
        "checkpoint_00050000.pt"
    )
    stage1_checkpoint: str = (
        "/data/jizy/phys_world_outputs/multi_view_trellis_stage1_new_v4/"
        "checkpoint_00001000.pt"
    )
    stage2_checkpoint: str = (
        "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage2/"
        "checkpoint_00002500.pt"
    )
    stage3_checkpoint: str = (
        "/data/jizy/phys_world_outputs/multi_view_trellisv2_stage3_v2/"
        "checkpoint_00000500.pt"
    )
    stage1_config: str = str(
        Path(__file__).resolve().parents[1]
        / "multi_view_trellisv2_stage1/config.yaml"
    )
    stage2_config: str = str(
        Path(__file__).resolve().parents[1]
        / "multi_view_trellisv2_stage2/config.yaml"
    )
    stage3_config: str = str(
        Path(__file__).resolve().parents[1]
        / "multi_view_trellisv2_stage3/config.yaml"
    )
    dino_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DINOv3"
    vecsetx_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/VecSetX/weights/checkpoint-110.pth"
    isaac_python: str = "/data/jizy/tools/isaac_sim/python.sh"
    front3d_render_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-TEST-RENDER"
    front3d_scene_root: str = "/data2/jizy/phys_world_data_2/3D_FRONT/3D-FRONT-TEST-SCENE"


@dataclass
class InferenceConfig:
    seed: int = 20260903
    view_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    subsets: list[str] = field(default_factory=lambda: ["process"])
    instance_batch_size: int = 2
    dino_crop_batch_size: int = 4
    max_objects: int = 64
    stage1_steps: int = 50
    stage2_steps: int = 12
    stage3_steps: int = 12
    # Skip the learned stage-3 material flow/decoder and export a neutral
    # debug material instead.  Keep the default backward-compatible; the
    # pipeline config can opt in explicitly for geometry debugging.
    skip_material_inference: bool = False
    # Applies to every inference stage, including DTT centres.
    depth_source: str = "gt"


@dataclass
class ExportConfig:
    decimation_target: int = 100000
    texture_size: int = 1024


@dataclass
class RenderConfig:
    enabled: bool = True
    renderer: str = "RayTracedLighting"
    warmup_frames: int = 8
    frames_per_view: int = 4
    dome_intensity: float = 1000.0
    key_light_intensity: float = 1.0
    fill_light_intensity: float = 0.25
    focal_length_m: float = 0.05


@dataclass
class EvaluationConfig:
    surface_samples: int = 100000


@dataclass
class AlignmentConfig:
    """One shared uniform scale + XYZ translation; rotation is always fixed."""
    enabled: bool = False
    transform: str = "scale_translation"  # the only supported production alignment
    backend: str = "auto"  # cpu / cuda; auto uses NumPy for small object lists
    iterations: int = 40
    population: int = 48
    polish_starts: int = 3
    polish_iterations: int = 45
    batch_size: int = 32
    hull_workers: int = 4  # retained for offline rotation ablations; unused by this solver
    scale_min: float = 0.05
    scale_max: float = 20.0


@dataclass
class DepthConfig:
    da3_checkpoint: str = "/home/jizy/project/phys_world/checkpoints/DepthAnything3/DA3NESTED-GIANT-LARGE-1.1"
    camera_source: str = "gt"  # gt-conditioned DA3 or predicted cameras
    precision: str = "bf16"
    parameter_dtype: str = "bf16"


@dataclass
class Fire3DConfig:
    root: str = "/home/jizy/project/phys_world/exp/fire3d"
    python: str = "/home/jizy/anaconda3/envs/fire3d/bin/python"
    protocol: str = "/home/jizy/project/phys_world/exp/fire3d/configs/inference/fire3d_single_image_v1.json"
    multiview_protocol: str = "/home/jizy/project/phys_world/exp/fire3d/configs/inference/fire3d_scannetpp_v1.json"
    protocol_overrides: dict[str, Any] = field(default_factory=dict)
    # Accepted for old saved worker configs; matching no longer uses thresholds.
    min_mask_iou: float = 0.1
    min_foreground_fraction: float = 0.5


@dataclass
class HoloSceneConfig:
    root: str = "/home/jizy/project/phys_world/exp/HoloScene"
    python: str = "/data/jizy/phys_world_exp/HoloScene/envs/holoscene/bin/python"
    storage_root: str = "/data/jizy/phys_world_exp/HoloScene"
    train_conf: str = "/home/jizy/project/phys_world/exp/HoloScene/confs/replica/room_0/replica_room_0.conf"
    post_conf: str = "/home/jizy/project/phys_world/exp/HoloScene/confs/replica/room_0/replica_room_0_post.conf"
    normal_checkpoint: str = "/data/jizy/phys_world_exp/HoloScene/models/marigold-normals"
    iterations: int = 100000
    image_size: int = 512
    mesh_resolution: int = 512
    completion: bool = True
    # Dotted HOCON keys for the official model/loss settings.
    config_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class MIDIConfig:
    root: str = "/home/jizy/project/phys_world/exp/MIDI-3D"
    python: str = "/data/jizy/phys_world_exp/MIDI-3D/venv/bin/python"
    storage_root: str = "/data/jizy/phys_world_exp/MIDI-3D"
    weights: str = "/data/jizy/phys_world_exp/MIDI-3D/pretrained_weights/MIDI-3D"
    num_inference_steps: int = 50
    guidance_scale: float = 7.0
    do_image_padding: bool = False
    vae_slicing: bool = True


@dataclass
class SceneGenConfig:
    root: str = "/data/jizy/phys_world_exp/SceneGen/src"
    python: str = "/data/jizy/phys_world_exp/SceneGen/envs/scenegen-py310-cu118/bin/python"
    storage_root: str = "/data/jizy/phys_world_exp/SceneGen"
    checkpoint: str = "/data/jizy/phys_world_exp/SceneGen/checkpoints/scenegen"
    dino_source: str = "/data/jizy/phys_world_exp/shared/src/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    dino_checkpoint: str = "/data/jizy/phys_world_exp/SceneGen/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
    sparse_structure_sampler_params: dict[str, Any] = field(default_factory=lambda: dict(
        steps=25, cfg_strength=5.0, cfg_interval=[0.5, 1.0], rescale_t=3.0))
    slat_sampler_params: dict[str, Any] = field(default_factory=lambda: dict(
        steps=25, cfg_strength=5.0, cfg_interval=[0.5, 1.0], rescale_t=3.0))


@dataclass
class ThreeDFixerConfig:
    root: str = "/data/jizy/phys_world_exp/3D-Fixer/src/3D-Fixer"
    python: str = "/data/jizy/phys_world_exp/3D-Fixer/venv/bin/python"
    storage_root: str = "/data/jizy/phys_world_exp/3D-Fixer"
    model_dir: str = "/data/jizy/phys_world_exp/3D-Fixer/models/3D-Fixer"
    dino_source: str = "/data/jizy/phys_world_exp/shared/src/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    dino_checkpoint: str = "/data/jizy/phys_world_exp/3D-Fixer/models/dinov2_vitl14_reg4_pretrain.pth"
    compile: bool = False
    valid_ratio_threshold: float = 0.005
    sparse_structure_sampler_params: dict[str, Any] = field(default_factory=dict)
    slat_sampler_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class CodexConfig:
    binary: str = "/home/jizy/.vscode-server/extensions/openai.chatgpt-26.1021.22027-linux-x64/bin/linux-x86_64/codex"
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "xhigh"
    prepare_only: bool = False
    timeout_seconds: int = 14400


@dataclass
class PipelineConfig:
    method: str = "ours"
    depth: DepthConfig = field(default_factory=DepthConfig)
    fire3d: Fire3DConfig = field(default_factory=Fire3DConfig)
    holoscene: HoloSceneConfig = field(default_factory=HoloSceneConfig)
    midi: MIDIConfig = field(default_factory=MIDIConfig)
    scenegen: SceneGenConfig = field(default_factory=SceneGenConfig)
    three_d_fixer: ThreeDFixerConfig = field(default_factory=ThreeDFixerConfig)
    codex: CodexConfig = field(default_factory=CodexConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def default_output_dir(self, view_selection: str = "region") -> str:
        subsets = "_".join(self.inference.subsets)
        region_suffix = "_multi_region" if view_selection == "proportional" else ""
        suffix = "_predcam" if self.inference.depth_source == "da3" and self.depth.camera_source == "predicted" else ""
        return f"/data/jizy/phys_world_outputs/infer_output/pipeline_{self.method}_{subsets}_{self.inference.depth_source}{region_suffix}{suffix}"

    def validate(self) -> None:
        from .methods import requirements
        requirements(self.method)
        if not self.inference.subsets or set(self.inference.subsets) - set(SUPPORTED_SUBSETS):
            raise ValueError("subsets must contain 3DFRONT, process and/or art")
        if "art" in self.inference.subsets and self.method not in {"ours", "fire3d", "scenegen", "codex"}:
            raise ValueError("art is supported only by ours, fire3d, scenegen and codex")
        if self.method == "codex":
            if set(self.inference.subsets) - {"process", "art"}:
                raise ValueError("codex supports only process and art")
            if any(value not in {1, 2, 4, 8, 16} for value in self.inference.view_buckets):
                raise ValueError("codex view_buckets must be a subset of [1,2,4,8,16]")
            if self.depth.camera_source != "gt":
                raise ValueError("codex requires GT camera intrinsics and extrinsics")
            if not isinstance(self.codex.prepare_only, bool) or self.codex.timeout_seconds < 1:
                raise ValueError("invalid codex prepare_only or timeout_seconds")
        if self.depth.camera_source not in {"gt", "predicted"}:
            raise ValueError("depth.camera_source must be gt or predicted")
        if self.inference.depth_source == "gt" and self.depth.camera_source != "gt":
            raise ValueError("GT depth requires GT cameras (depth.camera_source: gt)")
        if self.depth.precision not in {"fp32", "fp16", "bf16"} or self.depth.parameter_dtype not in {"fp32", "fp16", "bf16"}:
            raise ValueError("depth precision and parameter_dtype must be fp32, fp16 or bf16")
        if not isinstance(self.fire3d.protocol_overrides, Mapping):
            raise ValueError("fire3d.protocol_overrides must be a mapping")
        if self.method == "holoscene":
            if min(self.holoscene.iterations, self.holoscene.image_size, self.holoscene.mesh_resolution) < 1:
                raise ValueError("holoscene iterations, image_size and mesh_resolution must be positive")
        if self.method == "midi" and self.inference.max_objects > 255:
            raise ValueError("MIDI's PNG labels support at most 255 foreground instances")
        if int(self.inference.seed) < 0:
            raise ValueError("seed must be nonnegative")
        if self.inference.depth_source not in {"gt", "da3"}:
            raise ValueError("depth_source must be gt or da3")
        allowed = {1, 2, 4, 8, 16, 32}
        buckets = [int(value) for value in self.inference.view_buckets]
        if not buckets or any(value not in allowed for value in buckets):
            raise ValueError("view_buckets must be a non-empty subset of [1,2,4,8,16,32]")
        if int(self.inference.instance_batch_size) < 1:
            raise ValueError("instance_batch_size must be positive")
        if int(self.inference.dino_crop_batch_size) < 1:
            raise ValueError("dino_crop_batch_size must be positive")
        if int(self.inference.max_objects) < 1:
            raise ValueError("max_objects must be positive")
        for name in ("stage1_steps", "stage2_steps", "stage3_steps"):
            if int(getattr(self.inference, name)) < 1:
                raise ValueError(f"{name} must be positive")
        if int(self.export.decimation_target) < 1 or int(self.export.texture_size) < 1:
            raise ValueError("export decimation_target and texture_size must be positive")
        if int(self.render.warmup_frames) < 0 or int(self.render.frames_per_view) < 1:
            raise ValueError("render frame counts are invalid")
        if int(self.evaluation.surface_samples) < 1:
            raise ValueError("evaluation surface_samples must be positive")
        if self.alignment.transform != "scale_translation":
            raise ValueError("alignment.transform must be scale_translation; rotation is fixed")
        if self.alignment.backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("alignment.backend must be auto, cpu or cuda")
        for name in ("iterations", "polish_iterations", "polish_starts", "batch_size", "population", "hull_workers"):
            value = getattr(self.alignment, name)
            minimum = 8 if name == "population" else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"alignment.{name} must be an integer >= {minimum}")
        if not isinstance(self.alignment.enabled, bool):
            raise ValueError("alignment.enabled must be boolean")
        lo, hi = self.alignment.scale_min, self.alignment.scale_max
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= 1 <= hi and lo < hi):
            raise ValueError("alignment scale bounds must be finite, positive and include 1")



def _section(cls: type, value: Mapping[str, Any] | None):
    payload = dict(value or {})
    allowed = set(cls.__dataclass_fields__)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {unknown}")
    return cls(**payload)


def config_from_dict(payload: Mapping[str, Any]) -> PipelineConfig:
    if not isinstance(payload, Mapping):
        raise TypeError("pipeline configuration must be a mapping")
    payload = dict(payload)
    allowed = set(PipelineConfig.__dataclass_fields__)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"unknown pipeline configuration sections: {unknown}")
    config = PipelineConfig(
        method=payload.get("method", "ours"),
        depth=_section(DepthConfig, payload.get("depth")),
        fire3d=_section(Fire3DConfig, payload.get("fire3d")),
        holoscene=_section(HoloSceneConfig, payload.get("holoscene")),
        midi=_section(MIDIConfig, payload.get("midi")),
        scenegen=_section(SceneGenConfig, payload.get("scenegen")),
        three_d_fixer=_section(ThreeDFixerConfig, payload.get("three_d_fixer")),
        codex=_section(CodexConfig, payload.get("codex")),
        paths=_section(PathsConfig, payload.get("paths")),
        inference=_section(InferenceConfig, payload.get("inference")),
        export=_section(ExportConfig, payload.get("export")),
        render=_section(RenderConfig, payload.get("render")),
        evaluation=_section(EvaluationConfig, payload.get("evaluation")),
        alignment=_section(AlignmentConfig, payload.get("alignment")),
    )
    for name in PathsConfig.__dataclass_fields__:
        if getattr(config.paths, name):
            setattr(config.paths, name, str(Path(getattr(config.paths, name)).expanduser()))
    config.validate()
    return config


def merge_config(base: Mapping, override: Mapping) -> dict:
    result = dict(base)
    for key, value in override.items():
        result[key] = merge_config(result[key], value) if isinstance(value, Mapping) and isinstance(result.get(key), Mapping) else value
    return result


def _load_yaml(path: Path, stack=()) -> dict:
    path = path.expanduser().resolve()
    if path in stack:
        raise ValueError(f"cyclic config extends: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise TypeError("pipeline configuration must be a mapping")
    parent = payload.pop("extends", None)
    return merge_config(_load_yaml(path.parent / parent, (*stack, path)), payload) if parent else dict(payload)


def load_config(path: str | Path) -> PipelineConfig:
    return config_from_dict(_load_yaml(Path(path)))


def load_saved_config(path: str | Path) -> PipelineConfig:
    """Read a resolved run configuration for diagnostics."""
    from multi_view_trellisv2_common.scene_index import merge_staged_subsets

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    paths = payload.get("paths", {})
    paths.pop("test_scenes", None)
    paths.pop("scene_index", None)
    inference = payload.get("inference", {})
    if "subsets" in inference:
        inference["subsets"] = merge_staged_subsets(inference["subsets"])
    return config_from_dict(payload)


__all__ = [
    "SUPPORTED_SUBSETS",
    "DepthConfig", "Fire3DConfig", "HoloSceneConfig", "MIDIConfig", "SceneGenConfig", "ThreeDFixerConfig", "CodexConfig", "ExportConfig", "InferenceConfig", "PathsConfig", "PipelineConfig",
    "RenderConfig", "EvaluationConfig", "AlignmentConfig", "config_from_dict", "load_config", "load_saved_config", "merge_config",
]
