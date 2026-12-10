"""Run official HoloScene reconstruction and object completion in its own environment."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from pipeline.methods.holoscene.debug import DebugRecorder


def build_config(source, settings, input_dir, stop_iter):
    from pyhocon import ConfigFactory

    conf = ConfigFactory.parse_file(str(source))
    for key, value in settings["config_overrides"].items():
        conf.put(key, value)
    conf.put("train.expname", "pipeline_holoscene")
    conf.put("train.dataset_class", "pipeline.methods.holoscene.dataset.HoloSceneDataset")
    conf["dataset"] = ConfigFactory.from_dict({
        "data_root_dir": str(input_dir.parent),
        "data_dir": input_dir.name,
        "img_res": [settings["image_size"], settings["image_size"]],
        "fix_length": 100,
        "test_split": False,
    })
    conf.put("train.stop_iter", stop_iter)
    conf.put("train.max_total_iters", max(conf.get_int("train.max_total_iters", 100000), stop_iter))
    conf.put("train.plot_freq", stop_iter // 100)
    conf.put("train.checkpoint_freq", stop_iter // 100)
    conf.put("plot.resolution", settings["mesh_resolution"])
    return conf


def write_config(path, conf):
    from pyhocon import HOCONConverter

    path.write_text(HOCONConverter.to_hocon(conf) + "\n")


def run(job):
    settings = job["settings"]
    repo = Path(settings["root"]).resolve()
    input_dir = Path(job["input_dir"]).resolve()
    native_dir = Path(job["native_dir"]).resolve()
    native_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.path.insert(1, str(repo / "MVMeshRecon"))
    os.environ["WANDB_MODE"] = "disabled"

    import numpy as np
    import torch

    seed = int(job["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    debug = DebugRecorder(native_dir / 'debug', job)

    normal_command = [
        sys.executable, str(repo / "marigold/run.py"),
        "--checkpoint", str(settings["normal_checkpoint"]),
        "--modality", "normals",
        "--input_rgb_dir", str(input_dir / "images"),
        "--output_dir", str(input_dir),
        "--fp16", "--processing_res", str(settings["image_size"]),
        "--denoise_steps", "1", "--ensemble_size", "1", "--seed", str(seed),
    ]
    subprocess.run(normal_command, cwd=repo, check=True)

    stop_epoch = math.ceil(int(settings["iterations"]) / 100)
    stop_iter = stop_epoch * 100
    stage1_conf = build_config(settings["train_conf"], settings, input_dir, stop_iter)
    post_conf = build_config(settings["post_conf"], settings, input_dir, stop_iter)
    stage1_conf_path = native_dir / "stage1.conf"
    post_conf_path = native_dir / "post.conf"
    write_config(stage1_conf_path, stage1_conf)
    write_config(post_conf_path, post_conf)

    from training.holoscene_train import HoloSceneTrainRunner
    debug.install_stage1(HoloSceneTrainRunner)

    exps_folder = native_dir / "exps"
    common = dict(
        batch_size=1, nepochs=2000, expname="", gpu_index=0,
        exps_folder_name=str(exps_folder), ft_folder=None, use_wandb=False,
    )
    stage1 = HoloSceneTrainRunner(
        conf=str(stage1_conf_path), description="stage1", is_continue=False,
        timestamp="latest", checkpoint="latest", **common,
    )
    stage1.run()
    stage1_timestamp = stage1.timestamp
    stage1_mesh_dir = Path(stage1.plots_dir).resolve()
    stage1_checkpoint = (Path(stage1.checkpoints_path) / "ModelParameters" / f"{stop_epoch}.pth").resolve()
    del stage1
    gc.collect()
    torch.cuda.empty_cache()

    if settings["completion"]:
        from training.holoscene_train_post import HoloSceneTrainPostRunner
        debug.install_completion(HoloSceneTrainPostRunner)

        post = HoloSceneTrainPostRunner(
            conf=str(post_conf_path), description="post", is_continue=True,
            timestamp=stage1_timestamp, checkpoint=str(stop_epoch),
            scan_id=-1, do_vis=True, enable_physics=False, **common,
        )
        post.run()
        mesh_dir = Path(post.plots_dir).resolve() / "coarse_recon_obj_sim_mesh"
        mesh_kind = "completed"
    else:
        mesh_dir = stage1_mesh_dir
        mesh_kind = "surface"

    result = dict(
        mesh_dir=str(mesh_dir), mesh_kind=mesh_kind, epoch=stop_epoch,
        stage1_checkpoint=str(stage1_checkpoint), stage1_timestamp=stage1_timestamp,
        completion=bool(settings["completion"]), physics=False,
        normal_checkpoint=str(settings["normal_checkpoint"]),
        requested_iterations=int(settings["iterations"]),
        rounded_stop_iter=stop_iter,
        stage1_optimizer_updates=(stop_epoch + 1) * 100,
        mesh_export_schedule="Stock last-epoch periodic extraction and unconditional final export",
    )
    (native_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.job.read_text())), indent=2), flush=True)


if __name__ == "__main__":
    main()
