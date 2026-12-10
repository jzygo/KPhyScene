"""One explicit configuration; training configurations stay checkpoint-owned."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = Path("/data/jizy/phys_world_outputs")
DEFAULT_STAGE1_CHECKPOINT = str(
    OUTPUTS / "multi_view_trellis_stage1_new_v4_multi_view/checkpoint_00020000.pt"
)
CHECKPOINT_4200 = (
    OUTPUTS / "new_particulate/new-particulate-B_2026-11-15T00-06-35/checkpoint-0004200/model.pt"
)


def particulate_config(checkpoint):
    path = Path(checkpoint).expanduser().resolve()
    if path == CHECKPOINT_4200.resolve():
        return path.parent.parent / "config.yaml"
    return None


@dataclass
class Config:
    output: str = str(ROOT / "output")
    python: str = "/home/jizy/anaconda3/envs/env/bin/python"
    physics_python: str = str(ROOT.parent / "physics_optimization/.venv/bin/python")
    isaac_python: str = "/data/jizy/tools/isaac_sim/python.sh"
    blender: str = "/home/jizy/tool/blender/blender"
    dataset_root: str = (
        "/data2/jizy/phys_world_data_2/prepare_scenes/.staging/derived_new_camera"
    )
    dtt: str = str(
        OUTPUTS / "depth_to_translation_v2_multi_view/checkpoint_00054500.pt"
    )
    stage1: str = DEFAULT_STAGE1_CHECKPOINT
    stage2: str = str(OUTPUTS / "multi_view_trellisv2_stage2/checkpoint_00000600.pt")
    stage3: str = str(OUTPUTS / "multi_view_trellisv2_stage3_v3/checkpoint_00002600.pt")
    joints: dict = field(default_factory=lambda: {"ours_4200": str(CHECKPOINT_4200)})
    joint_config: str | None = None
    relations: str = str(OUTPUTS / "ft_d3_mini_v1/checkpoint_00000800.pt")
    seed: int = 20261027
    render_size: int = 512
    motion_frames: int = 32
    render_samples: int = 16
    render_views: int = 4
    camera_light_power: float = 60.0
    camera_light_size: float = 1.5
    instance_batch_size: int = 1
    max_objects: int = 128
    no_mat: bool = False
    infer_joints: bool = False
    optimize_physics: bool = False

    def joint_config_path(self, checkpoint):
        return Path(self.joint_config) if self.joint_config else particulate_config(checkpoint)

    def joint_files(self):
        files = list(self.joints.values())
        files.extend(str(path) for checkpoint in self.joints.values()
                     if (path := self.joint_config_path(checkpoint)) is not None)
        return files

    def to_dict(self):
        return asdict(self)

    def pipeline_config(self, subsets):
        from pipeline.config import PipelineConfig

        cfg = PipelineConfig()
        cfg.paths.dataset_root = self.dataset_root
        for target, source in [
            ("dtt_checkpoint", self.dtt),
            ("stage1_checkpoint", self.stage1),
            ("stage2_checkpoint", self.stage2),
            ("stage3_checkpoint", self.stage3),
        ]:
            setattr(cfg.paths, target, source)
        cfg.inference.subsets = list(subsets)
        cfg.inference.seed = self.seed
        cfg.inference.depth_source = "gt"
        cfg.inference.skip_material_inference = self.no_mat
        cfg.inference.instance_batch_size = self.instance_batch_size
        cfg.inference.max_objects = self.max_objects
        cfg.depth.camera_source = "gt"
        cfg.alignment.enabled = False
        cfg.render.enabled = False
        return cfg
