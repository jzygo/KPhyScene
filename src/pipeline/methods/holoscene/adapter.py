"""Shared observations → official HoloScene → shared world-space objects."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp

from pipeline.contracts import Reconstruction
from pipeline.datasets.scene import write_scene_index
from pipeline.runtime.io import _json_dump
from .inputs import prepare_input
from .outputs import export_prediction
from .runtime import native_environment


def run(inputs, context):
    config = context.config.holoscene
    dest = context.scene_dir
    log = dest / 'holoscene.log'
    settings = asdict(config)
    _json_dump(dest / 'holoscene_config.json', settings)
    write_scene_index(inputs.source, dest / 'input_scene_index.json')
    workspace = Path(mkdtemp(prefix='.holoscene-', dir=dest))
    print(f'HoloScene workspace (retained on failure): {workspace}', flush=True)
    input_dir = prepare_input(inputs, workspace / 'input', config.image_size,
                              max_objects=context.config.inference.max_objects)
    native_dir = workspace / 'native'
    job = workspace / 'job.json'
    _json_dump(job, dict(input_dir=str(input_dir), native_dir=str(native_dir),
                         seed=context.task.seed, settings=settings))
    command = [config.python, str(Path(__file__).with_name('native.py')), '--job', str(job)]
    with log.open('w') as handle, context.timer.measure('holoscene_process_including_model_load'):
        subprocess.run(command, cwd=config.root, env=native_environment(config, context.physical_gpu),
                       stdout=handle, stderr=subprocess.STDOUT, check=True)
    result = json.loads((native_dir / 'result.json').read_text())
    records, metadata = export_prediction(input_dir, result, dest)
    # Native scene checkpoints are optimization state, not reusable model weights.
    native_report = {key: value for key, value in result.items()
                     if key not in {'mesh_dir', 'stage1_checkpoint'}}
    _json_dump(dest / 'holoscene_result.json', native_report)
    metadata['inference_timing_scope'] = 'Shared DA3 calls plus HoloScene subprocess wall time (normal priors, optimization, completion, model loading and native I/O)'
    reconstruction = Reconstruction(records, dict(instance_source='gt', pose_source='shared_depth_cameras',
                                     normal_source='marigold', completion=config.completion,
                                     physics_validation=False, material_decoded=False),
                                     dict(holoscene_normal=config.normal_checkpoint,
                                          wonder3d=str(Path(config.root) / 'ckpts') if config.completion else None),
                                     metadata)
    shutil.rmtree(workspace)
    return reconstruction
