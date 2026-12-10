"""Shared render manifests, Isaac execution and comparison images."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import subprocess
from pipeline.config import PipelineConfig
from pipeline.runtime.io import _json_dump, _save_selected_masks

def _render_scene(
    config: PipelineConfig,
    scene_dir: Path,
    sample: Any,
    objects: Sequence[Mapping[str, Any]],
    *,
    physical_gpu: int,
    scene_glb: Path | None = None,
) -> dict[str, Any]:
    mask_paths = _save_selected_masks(scene_dir, sample)
    scene_glb = Path(scene_glb) if scene_glb is not None else scene_dir / "predicted_scene.glb"
    manifest = {
        "scene_id": sample.scene_id,
        "subset": sample.subset,
        "scene_glb": str(scene_glb),
        "selected_rgb_dir": str(scene_dir / "selected_rgb"),
        "selected_mask_dir": str(scene_dir / "selected_masks"),
        "rendered_rgb_dir": str(scene_dir / "rendered_rgb"),
        "comparisons_dir": str(scene_dir / "comparisons"),
        "objects": list(objects),
        "frames": [
            {
                "view_index": int(frame["view_index"]),
                "camera": frame["camera"],
                "mask_path": mask_paths[position],
            }
            for position, frame in enumerate(sample.frames)
        ],
        "render": {
            "renderer": config.render.renderer,
            "skip_material_inference": bool(config.inference.skip_material_inference),
            "material_mode": (
                "neutral_debug"
                if config.inference.skip_material_inference
                else "inferred_pbr"
            ),
            "warmup_frames": int(config.render.warmup_frames),
            "frames_per_view": int(config.render.frames_per_view),
            "dome_intensity": float(config.render.dome_intensity),
            "key_light_intensity": float(config.render.key_light_intensity),
            "fill_light_intensity": float(config.render.fill_light_intensity),
            "focal_length_m": float(config.render.focal_length_m),
            "physical_gpu": int(physical_gpu),
        },
    }
    path = scene_dir / "render_manifest.json"
    _json_dump(path, manifest)
    return _render_manifest(config, path)


def _render_manifest(
    config: PipelineConfig, path: Path, *, gpu_override: int | None = None
) -> dict[str, Any]:
    """Render an existing manifest through the same backend as new inference."""
    path = Path(path).resolve()
    scene_dir = path.parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    indices = [int(frame["view_index"]) for frame in manifest["frames"]]
    mask_paths = [frame.get("mask_path") for frame in manifest["frames"]]
    if not config.render.enabled:
        return {"enabled": False, "manifest": str(path)}
    command = [
        config.paths.isaac_python,
        str(Path(__file__).with_name("isaac.py")),
        "--manifest",
        str(path),
    ]
    if gpu_override is not None:
        command.extend(["--gpu", str(gpu_override)])
    rendered_paths = [
        Path(manifest["rendered_rgb_dir"]) / f"view_{index:04d}.png" for index in indices
    ]
    previous = {p: p.stat().st_mtime_ns for p in rendered_paths if p.is_file()}

    def missing_outputs():
        # A renderer that silently exits must not reuse last run's images and
        # be reported as successful during --overwrite / backend migration.
        return [p for p in rendered_paths if not p.is_file() or p.stat().st_mtime_ns == previous.get(p)]

    log = scene_dir / "isaac_render.log"
    from pipeline.rendering.runtime import isaac_environment

    render_env = isaac_environment()
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
            env=render_env,
        )
    missing_rendered = missing_outputs()
    isaac_log_text = log.read_text(encoding="utf-8", errors="replace")
    vulkan_failure_markers = (
        "Vulkan preflight failed:",
        "VkResult: ERROR_INCOMPATIBLE_DRIVER",
        "Failed to create any GPU devices",
        "GPU Foundation is not initialized",
        "no valid foundation interface",
        "had no GPU foundation",
    )
    isaac_vulkan_failed = any(
        marker in isaac_log_text for marker in vulkan_failure_markers
    )
    used_backend = "isaac_sim"
    if completed.returncode != 0:
        raise RuntimeError(
            f"Isaac Sim rendering failed with code {completed.returncode}; see {log}"
        )
    elif missing_rendered:
        raise RuntimeError(
            f"Isaac Sim exited without producing {len(missing_rendered)} rendered images; "
            f"see {log}"
        )

    from pipeline.rendering.isaac import _save_comparison

    comparison_paths = []
    for position, (index, rendered_path) in enumerate(
        zip(indices, rendered_paths)
    ):
        comparison_path = Path(manifest["comparisons_dir"]) / f"view_{int(index):04d}.png"
        _save_comparison(
            Path(manifest["selected_rgb_dir"]) / f"view_{int(index):04d}.png",
            rendered_path,
            comparison_path,
            mask=mask_paths[position],
            render_label="Isaac Sim reconstruction",
        )
        comparison_paths.append(comparison_path)
    missing = [
        output_path
        for output_path in (*rendered_paths, *comparison_paths)
        if not output_path.is_file()
    ]
    if missing:
        raise RuntimeError(f"renderer did not produce {len(missing)} expected images")
    return {
        "enabled": True,
        "backend": used_backend,
        "manifest": str(path),
        "log": str(log),
        "isaac_vulkan_failed": bool(isaac_vulkan_failed),
    }
