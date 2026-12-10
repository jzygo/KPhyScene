"""Render existing pipeline manifests without repeating model inference."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
from threading import Lock
from typing import Any

from pipeline.rendering.isaac import _save_comparison
from pipeline.config import PipelineConfig
from .runner import _render_manifest


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _render_one(
    manifest_path: Path, blender: Path, script: Path, overwrite: bool,
    *, backend: str = "isaac", isaac_python: str = "/data/jizy/tools/isaac_sim/python.sh",
    gpu: int | None = None, gpu_lock=None,
) -> dict[str, Any]:
    if gpu_lock is not None:
        with gpu_lock:
            return _render_one(manifest_path, blender, script, overwrite,
                               backend=backend, isaac_python=isaac_python, gpu=gpu)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scene_dir = manifest_path.parent
    indices = [int(frame["view_index"]) for frame in manifest["frames"]]
    rendered = [Path(manifest["rendered_rgb_dir"]) / f"view_{index:04d}.png" for index in indices]
    comparisons = [Path(manifest["comparisons_dir"]) / f"view_{index:04d}.png" for index in indices]
    needs_render = overwrite or any(not path.is_file() for path in rendered)
    log = scene_dir / "blender_render.log"
    return_code = 0
    used_backend = "existing"
    for prior in (scene_dir / "render_status.json", scene_dir / "summary.json"):
        if prior.is_file():
            record = json.loads(prior.read_text())
            used_backend = record.get("backend", record.get("render", {}).get("backend", used_backend))
            break
    error = None
    if needs_render and backend != "blender":
        config = PipelineConfig()
        config.paths.isaac_python = isaac_python
        log = scene_dir / "isaac_render.log"
        try:
            result = _render_manifest(config, manifest_path, gpu_override=gpu)
            used_backend = result["backend"]
            log = Path(result["log"])
        except Exception as exc:
            return_code = 1
            used_backend = "failed"
            error = str(exc)
    elif needs_render:
        used_backend = "blender"
        previous = {path: path.stat().st_mtime_ns for path in rendered if path.is_file()}
        command = [
            str(blender),
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            "--manifest",
            str(manifest_path),
        ]
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT, check=False
            )
        return_code = int(completed.returncode)
        if return_code == 0 and any(
            not path.is_file() or path.stat().st_mtime_ns == previous.get(path)
            for path in rendered
        ):
            return_code = 1
            error = "Blender exited without updating all expected rendered images"
    missing_rendered = [str(path) for path in rendered if not path.is_file()]
    if return_code == 0 and not missing_rendered:
        for frame, index, rendered_path, comparison_path in zip(
            manifest["frames"], indices, rendered, comparisons
        ):
            _save_comparison(
                Path(manifest["selected_rgb_dir"]) / f"view_{index:04d}.png",
                rendered_path,
                comparison_path,
                render_label=("Isaac Sim reconstruction" if used_backend == "isaac_sim" else
                              "Blender reconstruction" if used_backend.startswith("blender") else
                              "Existing reconstruction"),
                mask=frame.get("mask_path"),
            )
    missing_comparisons = [str(path) for path in comparisons if not path.is_file()]
    status = {
        "scene_id": str(manifest["scene_id"]),
        "backend": used_backend,
        "status": (
            "complete"
            if return_code == 0 and not missing_rendered and not missing_comparisons
            else "failed"
        ),
        "return_code": return_code,
        "view_count": len(indices),
        "rendered_rgb": [str(path) for path in rendered],
        "comparisons": [str(path) for path in comparisons],
        "missing_rendered_rgb": missing_rendered,
        "missing_comparisons": missing_comparisons,
        "log": str(log),
        "error": error,
    }
    _write_json(scene_dir / "render_status.json", status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--blender", type=Path, default=Path("/home/jizy/tool/blender/blender")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", choices=("isaac", "blender"), default="isaac")
    parser.add_argument("--isaac-python", default="/data/jizy/tools/isaac_sim/python.sh")
    parser.add_argument("--gpu", type=int, help="override the physical GPU in the manifests")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    blender = args.blender.resolve()
    if args.backend == "blender" and not blender.is_file():
        raise FileNotFoundError(blender)
    if args.gpu is not None and args.gpu < 0:
        raise ValueError("gpu must be non-negative")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    manifests = sorted(output.glob("*/render_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"no render manifests below {output}")
    script = Path(__file__).with_name("blender.py").resolve()
    results: list[dict[str, Any]] = []
    gpu_ids = {manifest: (args.gpu if args.gpu is not None else int(
        json.loads(manifest.read_text())["render"].get("physical_gpu", 0)
    )) for manifest in manifests}
    locks = {gpu: Lock() for gpu in set(gpu_ids.values())}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _render_one, manifest, blender, script, bool(args.overwrite),
                backend=args.backend, isaac_python=args.isaac_python, gpu=args.gpu,
                gpu_lock=locks[gpu_ids[manifest]] if args.backend != "blender" else None,
            ): manifest
            for manifest in manifests
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result['scene_id']}: {result['status']} "
                f"({result['view_count']} views)",
                flush=True,
            )
    results.sort(key=lambda item: item["scene_id"])
    summary = {
        "backend": args.backend,
        "scene_count": len(results),
        "complete_count": sum(item["status"] == "complete" for item in results),
        "failed_count": sum(item["status"] != "complete" for item in results),
        "scenes": results,
    }
    _write_json(output / "render_repair_manifest.json", summary)
    if summary["failed_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
