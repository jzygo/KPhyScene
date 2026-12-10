"""Fire3D runs in its own Python environment; rendering stays in pipeline."""
import os
from pathlib import Path
import subprocess
import shutil
from tempfile import TemporaryDirectory

from pipeline.contracts import Reconstruction
from pipeline.runtime.io import _json_dump
from .inputs import native_dataset, prepare_input
from .outputs import export_prediction
from .protocol import make_protocol


def native_command(config, input_root, dest, scene_id, physical_gpu, dataset):
    # Invoke the same runner as `fire3d infer`, allowing protocol-defined weights.
    return [config.fire3d.python, str(Path(config.fire3d.root) / "eval/unified_percept_recon.py"),
            "--dataset", dataset, "--protocol-input-root", str(input_root),
            "--output-root", str(dest / "native"), "--protocol", str(dest / "protocol.json"),
            "--scene-id", scene_id, "--gpu", str(physical_gpu), "--skip-render"]


def run(inputs, context):
    config, dest = context.config, context.scene_dir
    view_count = len(inputs.source.frames)
    dataset = native_dataset(view_count)
    protocol = make_protocol(config, view_count)
    _json_dump(dest / "protocol.json", protocol)
    env = {key: value for key, value in os.environ.items() if not key.startswith("FF_")}
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    # Inherit neither another conda environment nor its C++ runtime.
    prefix = Path(config.fire3d.python).resolve().parent.parent
    runtime = prefix / "lib/libstdc++.so.6"
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("LD_PRELOAD", None)
    if runtime.is_file():
        env["LD_PRELOAD"] = str(runtime)
    log = dest / "fire3d.log"
    with TemporaryDirectory(prefix=".fire3d-", dir=dest) as directory:
        workspace = Path(directory)
        input_root = prepare_input(inputs, workspace)
        _json_dump(workspace / "protocol.json", protocol)
        command = native_command(config, input_root, workspace, inputs.source.scene_id,
                                 context.physical_gpu, dataset)
        with log.open("w") as handle, context.timer.measure("fire3d_process_including_model_load"):
            try:
                result = subprocess.run(command, cwd=config.fire3d.root, env=env,
                                        stdout=handle, stderr=subprocess.STDOUT)
            finally:
                native_logs = workspace / "native/logs"
                if native_logs.is_dir():
                    shutil.copytree(native_logs, dest / "fire3d_logs", dirs_exist_ok=True)
            if result.returncode:
                raise RuntimeError(f"Fire3D failed with exit code {result.returncode}; see {log}")
        # ScanNet++'s native exports are wall-aligned. Undo that known rigid
        # transform for the shared dataset-world evaluator, without GT fitting.
        coordinates = [config.fire3d.python, str(Path(__file__).with_name("native_coordinates.py")),
                       "--root", config.fire3d.root, "--input-root", str(input_root),
                       "--protocol", str(workspace / "protocol.json"),
                       "--scene-id", inputs.source.scene_id, "--dataset", dataset,
                       "--output", str(workspace / "coordinates.json")]
        with log.open("a") as handle:
            result = subprocess.run(coordinates, cwd=config.fire3d.root, env=env,
                                    stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Fire3D coordinate export failed; see {log}")
        records, metadata = export_prediction(inputs.source, workspace, dest,
                                              not config.inference.skip_material_inference, dataset)
    metadata["inference_timing_scope"] = "DA3 model calls plus Fire3D subprocess wall time (includes model loading and native I/O)"
    return Reconstruction(records, dict(instance_source="fire3d", pose_source="fire3d", view_count=view_count,
                                        predicted_object_count=len(records)),
                          dict(protocol=str(dest / "protocol.json"), da3=config.depth.da3_checkpoint if inputs.depth.source == "da3" else None), metadata)
