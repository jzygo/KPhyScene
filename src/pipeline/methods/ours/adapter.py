"""DTT → coarse geometry → shape → optional PBR reconstruction."""
from pipeline.contracts import Reconstruction
from .observations import _prepare_scene_observations
from .model_utils import _stage2_configs
from .stage1 import _run_stage1
from .stage2 import _run_stage2
from .stage3 import _run_stage3_and_export


def run(inputs, context):
    cfg, task, dest, device, timer = (context.config, context.task, context.scene_dir, context.device, context.timer)
    stage2, stage3 = _stage2_configs(cfg)
    stage1, sample, preparation = _prepare_scene_observations(cfg, task, dest, device, timer, inputs)
    objects, checkpoint1 = _run_stage1(cfg, stage1, sample, dest, device, stage2, timer)
    objects, checkpoint2 = _run_stage2(cfg, stage2, objects, device, timer)
    records, checkpoint3 = _run_stage3_and_export(cfg, stage3, objects, dest, device, timer)
    return Reconstruction(records, preparation, dict(
        dtt=cfg.paths.dtt_checkpoint, stage1=checkpoint1, stage2=checkpoint2, stage3=checkpoint3))
