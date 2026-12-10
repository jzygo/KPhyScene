"""Isaac-only entry point. Keep its Python 3.12 separate from model Python."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["server", "render"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--request")
    args = parser.parse_args()
    from pipeline.rendering.runtime import gpu_ordinals

    vg, cg = gpu_ordinals(args.gpu)
    from isaacsim import SimulationApp

    extra_args = [
        "--/renderer/multiGpu/autoEnable=0",
        "--/renderer/multiGpu/enabled=0",
    ]
    # Callers that discard generated assets can isolate the derived-geometry
    # store too, instead of merging/writing the installation's shared cache.
    engine_cache = os.environ.get("PHYS_WORLD_ENGINE_CACHE")
    if engine_cache:
        cache_path = Path(engine_cache).resolve()
        cache_path.mkdir(parents=True, exist_ok=True)
        extra_args.append(f"--/UJITSO/datastore/localCachePath={cache_path}")
    app = SimulationApp(
        dict(
            headless=True,
            active_gpu=vg,
            physics_gpu=cg,
            multi_gpu=False,
            max_gpu_count=1,
            width=512,
            height=512,
            renderer="RayTracedLighting",
            disable_viewport_updates=args.action != "render",
            extra_args=extra_args,
        )
    )
    if args.action == "render":
        from scene_physics.rendering import render

        render(Path(args.request), app)
        return
    from scene_physics.engine import run_job

    for line in sys.stdin:
        request = json.loads(line)
        try:
            run_job(Path(request["manifest"]))
            result = dict(ok=True)
        except Exception:
            result = dict(ok=False, error=traceback.format_exc())
        response = Path(request["response"])
        temporary = response.with_suffix(".tmp")
        temporary.write_text(json.dumps(result))
        temporary.replace(response)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
