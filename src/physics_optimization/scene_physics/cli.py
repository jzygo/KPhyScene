"""Public command line; datasets are kept separate in output and reporting."""

import sqlite3
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import shutil
import traceback
from .cache import Cache
from .geometry import DEFAULT_CHECKPOINT
from .inputs import discover
from .pipeline import run_partition
from .report import write_report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="D3 support-aware physical optimization and paired 5-second Isaac GIFs"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="One or more dataset directories, individual scene directories, or path-list files",
    )
    parser.add_argument(
        "--scene-list",
        action="append",
        default=[],
        help="UTF-8 file: one scene/dataset path per line; relative to this file",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[0],
        help="Physical nvidia-smi GPU indices; one worker per GPU",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--isaac-python", default="/data/jizy/tools/isaac_sim/python.sh"
    )
    parser.add_argument(
        "--scene-root",
        action="append",
        default=[],
        help="Optional original manifest root; normally discovered from selected RGB paths",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="First N scenes per input dataset; 0 means all",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--render-size", type=int, default=512, help="Longest side of each GIF panel"
    )
    parser.add_argument(
        "--max-input-views",
        type=int,
        default=0,
        help="0: every input camera; N: choose up to N cameras by object coverage",
    )
    parser.add_argument(
        "--no-legacy-cache",
        action="store_true",
        help="Recompute rather than import the frozen prior experiment",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only resolve and print input/output scene paths",
    )
    args = parser.parse_args(argv)
    if (
        args.limit < 0
        or args.max_input_views < 0
        or args.render_size < 128
        or args.batch_size < 1
        or len(set(args.gpus)) != len(args.gpus)
        or any(g < 0 for g in args.gpus)
    ):
        parser.error("Invalid limit, render size, batch size or GPU list")
    try:
        items = discover(args.inputs, args.scene_list, args.limit)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    output = args.output.expanduser().resolve()
    for item in items:
        if (
            output == item.directory
            or output in item.directory.parents
            or output.is_relative_to(item.directory)
        ):
            parser.error(f"Output must be separate from input scenes: {item.directory}")
    if args.dry_run:
        for item in items:
            print(f"{item.directory} -> {output / item.group / item.scene_id}")
        print(
            f"{len(items)} scenes in {len(set(i.group for i in items))} input datasets"
        )
        return 0
    if not args.checkpoint.is_file() or not Path(args.isaac_python).is_file():
        parser.error("Checkpoint or Isaac Python does not exist")
    output.mkdir(parents=True, exist_ok=True)
    cache = Cache(output / ".cache.sqlite3")
    cache.close()
    config = dict(
        output=str(output),
        checkpoint=str(args.checkpoint.resolve()),
        isaac_python=str(Path(args.isaac_python).resolve()),
        scene_roots=[str(Path(p).expanduser().resolve()) for p in args.scene_root],
        batch_size=args.batch_size,
        render_size=args.render_size,
        max_input_views=args.max_input_views,
        reuse_legacy=not args.no_legacy_cache,
    )
    partitions = [[] for _ in args.gpus]
    for index, item in enumerate(items):
        partitions[index % len(partitions)].append(item)
    results = []
    if len(args.gpus) == 1:
        results = run_partition(items, args.gpus[0], config)
    else:
        with ProcessPoolExecutor(
            max_workers=len(args.gpus), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(run_partition, part, gpu, config): part
                for part, gpu in zip(partitions, args.gpus)
                if part
            }
            for future in as_completed(futures):
                try:
                    results.extend(future.result())
                except Exception:
                    error = traceback.format_exc()
                    results.extend(
                        dict(
                            status="failed",
                            group=item.group,
                            scene_id=item.scene_id,
                            source=str(item.directory),
                            error=error,
                        )
                        for item in futures[future]
                    )
                    print(error, flush=True)
    order = {(item.group, item.scene_id): index for index, item in enumerate(items)}
    results.sort(key=lambda row: order[row["group"], row["scene_id"]])
    report = write_report(output, results)
    failed = [r for r in results if r["status"] != "complete"]
    if not failed:
        shutil.rmtree(output / ".work", ignore_errors=True)
    db = sqlite3.connect(output / ".cache.sqlite3", timeout=30)
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.execute("PRAGMA journal_mode=DELETE")
    db.close()
    print(f"{len(results) - len(failed)}/{len(results)} complete; {report}", flush=True)
    return 1 if failed else 0
