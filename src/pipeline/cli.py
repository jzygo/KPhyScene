"""Run any reconstruction method with shared inputs and evaluation."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
import argparse
import json
from pipeline.config import SUPPORTED_SUBSETS, load_config
from pipeline.datasets.catalog import _select_tasks
from pipeline.runtime.scheduler import _parse_gpu_ids, _schedule
from pipeline.runtime.worker import _worker_entry
_DEFAULT_CONFIG = Path(__file__).parent / "configs/ours_process.yaml"

def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from pipeline.methods import METHODS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(_DEFAULT_CONFIG))
    parser.add_argument("--method", choices=tuple(METHODS), default=None)
    parser.add_argument("--subsets", nargs="+", choices=SUPPORTED_SUBSETS)
    parser.add_argument("--view-buckets", nargs="+", type=int)
    parser.add_argument("--view-selection", choices=("region", "proportional"), default="region",
                        help="region: draw one cluster; proportional: divide the budget by cluster size")
    parser.add_argument("--camera-source", choices=("gt", "predicted"))
    parser.add_argument("--skip-material-inference", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num-scenes", type=int, default=1)
    parser.add_argument("--scene-ids", default=None, help="optional comma-separated exact scene ids")
    parser.add_argument("--gpus", default=None, help="physical GPU ids, for example 3,4,5")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--instance-batch-size", type=int, default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--depth-source", choices=("gt", "da3"), default=None)
    parser.add_argument("--stage1-steps", type=int, default=None)
    parser.add_argument("--stage2-steps", type=int, default=None)
    parser.add_argument("--stage3-steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--decimation-target", type=int, default=None)
    parser.add_argument("--texture-size", type=int, default=None)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Codex only: export clean observations and prompt; do not invoke Codex or evaluate")
    parser.add_argument("--_worker-task", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args._worker_task:
        raise SystemExit(_worker_entry(args._worker_task))
    config = load_config(args.config)
    if args.method is not None:
        config.method = args.method
    if args.prepare_only:
        if config.method != "codex":
            raise ValueError("--prepare-only is supported only by codex")
        config.codex.prepare_only = True
    if args.subsets is not None:
        config.inference.subsets = args.subsets
    if args.view_buckets is not None:
        config.inference.view_buckets = args.view_buckets
    if args.camera_source is not None:
        config.depth.camera_source = args.camera_source
    if args.skip_material_inference is not None:
        config.inference.skip_material_inference = args.skip_material_inference
    if args.depth_source is not None:
        config.inference.depth_source = args.depth_source
    if args.seed is not None:
        config.inference.seed = int(args.seed)
    if args.instance_batch_size is not None:
        config.inference.instance_batch_size = int(args.instance_batch_size)
    if args.max_objects is not None:
        config.inference.max_objects = int(args.max_objects)
    for name in ("stage1_steps", "stage2_steps", "stage3_steps"):
        value = getattr(args, name)
        if value is not None:
            setattr(config.inference, name, int(value))
    if args.output_dir is not None:
        config.paths.output_dir = str(Path(args.output_dir).expanduser())
    if args.decimation_target is not None:
        config.export.decimation_target = int(args.decimation_target)
    if args.texture_size is not None:
        config.export.texture_size = int(args.texture_size)
    if args.skip_render:
        config.render.enabled = False
    config.validate()
    config.paths.output_dir = str(Path(config.paths.output_dir or config.default_output_dir(args.view_selection)).expanduser().absolute())
    gpu_ids = _parse_gpu_ids(args.gpus)
    scene_ids = (
        [item.strip() for item in args.scene_ids.split(",") if item.strip()]
        if args.scene_ids
        else None
    )
    tasks = _select_tasks(
        config,
        num_scenes=args.num_scenes,
        scene_ids=scene_ids,
        view_selection=args.view_selection,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "gpus": gpu_ids,
                    "tasks": [task.to_dict() for task in tasks],
                    "config": config.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    raise SystemExit(_schedule(config, tasks, gpu_ids, overwrite=args.overwrite))
