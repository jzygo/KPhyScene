"""Inference from a scene manifest or from the Art and Process test sets."""

import argparse
from pathlib import Path

from .config import CHECKPOINT_4200, Config
from .runner import STAGES, run, worker


def gpu_list(value):
    """Parse physical GPU IDs without silently accepting empty/duplicate entries."""
    try:
        gpus = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("Expected comma-separated GPU IDs, e.g. 0,1,2,3")
    if any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError("GPU IDs must be unique nonnegative integers")
    return gpus


def add_output_options(parser):
    parser.add_argument("--joints", action=argparse.BooleanOptionalAction, default=False,
                        help="Infer joints and render joint motion")
    parser.add_argument("--physics", action=argparse.BooleanOptionalAction, default=False,
                        help="Optimize physical placement and render before/after rest")
    parser.add_argument("--render-size", type=int, default=Config.render_size)
    parser.add_argument("--motion-frames", type=int, default=Config.motion_frames)
    parser.add_argument("--render-samples", type=int, default=Config.render_samples)
    parser.add_argument("--render-views", type=int, default=Config.render_views,
                        help="Maximum input views to render (0: all); always render an overview")
    parser.add_argument("--dry-run", action="store_true", help="List inputs without loading models")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scene = sub.add_parser("scene", help="Reconstruct RGB-D or RGB scenes with instance masks and cameras")
    scene.add_argument("--input", required=True, type=Path, help="JSON input manifest")
    scene.add_argument("--output", required=True, type=Path, help="New directory for the final scene and objects")
    scene.add_argument("--gpu", type=int, default=7, help="Physical GPU ID (default: 7)")
    scene.add_argument("--pipeline-config", type=Path, help="Override the ours_art generation preset")
    scene.add_argument("--joint-checkpoint", type=Path, help="Override the New Particulate 4200 weights")
    scene.add_argument("--joint-config", type=Path, help="New Particulate training config for the selected weights")
    scene.add_argument("--without-depth", action="store_true", help="Ignore GT depth paths in existing manifests")
    scene.add_argument("--materials", action="store_true", help="Run the Stage3 material model")
    add_output_options(scene)
    batch = sub.add_parser("run", help="Infer all or selected scenes from the Art and Process test sets")
    batch.add_argument("--output", type=Path, default=Path(Config.output))
    batch.add_argument("--dataset-root", type=Path, default=Path(Config.dataset_root))
    devices = batch.add_mutually_exclusive_group()
    devices.add_argument("--gpu", type=int, default=7, help="Single physical GPU ID (default: 7)")
    devices.add_argument("--gpus", type=gpu_list, help="Physical GPU IDs, e.g. 0,1,2,3; one scene per GPU")
    selection = batch.add_mutually_exclusive_group()
    selection.add_argument("--scene", action="append", help="Exact test scene ID (repeatable)")
    selection.add_argument("--limit", type=int, help="Sample this many test scenes")
    batch.add_argument("--subset", "--subsets", nargs="+", choices=("art", "process"),
                       default=["art", "process"])
    batch.add_argument("--views", type=int, choices=(1, 2, 4, 8, 16),
                       help="Override the pipeline input-view budget")
    batch.add_argument("--no-mat", action="store_true", help="Skip Stage3 material inference")
    batch.add_argument("--instance-batch-size", type=int, default=Config.instance_batch_size)
    add_output_options(batch)
    child = sub.add_parser("worker")
    child.add_argument("--payload", required=True, type=Path)
    child.add_argument("--stage", required=True, choices=STAGES)
    child.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "worker":
        worker(args.payload, args.stage, args.gpu)
        return 0
    if (
        args.gpu < 0
        or args.render_size < 128
        or args.motion_frames < 4
        or args.render_samples < 1
        or args.render_views < 0
    ):
        parser.error("Invalid GPU or render setting")
    config = Config(
        output=str(args.output.resolve()), render_size=args.render_size,
        motion_frames=args.motion_frames, render_samples=args.render_samples,
        render_views=args.render_views, infer_joints=args.joints, optimize_physics=args.physics,
    )
    if args.command == "scene":
        from .scene_runner import run_scene

        config.no_mat = not args.materials
        if args.joints:
            checkpoint = (args.joint_checkpoint or CHECKPOINT_4200).resolve()
            config.joints = {"ours_4200": str(checkpoint)}
            config.joint_config = str((args.joint_config or checkpoint.parent.parent / "config.yaml").resolve())
        elif args.joint_checkpoint or args.joint_config:
            parser.error("--joint-checkpoint and --joint-config require --joints")
        return run_scene(args, config)

    from pipeline.datasets.catalog import _select_tasks

    if args.instance_batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid scene count or instance batch size")
    config.dataset_root = str(args.dataset_root.resolve())
    config.instance_batch_size = args.instance_batch_size
    config.no_mat = args.no_mat
    pipeline_config = config.pipeline_config(args.subset)
    if args.views is not None:
        pipeline_config.inference.view_buckets = [args.views]
    try:
        tasks = _select_tasks(pipeline_config, num_scenes=args.limit, scene_ids=args.scene, test_only=True)
    except (KeyError, ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    return run(config, tasks, args.gpu, args.dry_run, gpus=args.gpus)
