"""Validate requested deliverables before declaring a scene complete."""

from pathlib import Path

from PIL import Image

from .io import read_json, write_json


def validate_scene(config, scene_dir):
    scene_dir = Path(scene_dir)
    work = scene_dir / "artifacts"
    summary = read_json(work / "reconstruction/summary.json")
    visual = read_json(work / "visualization/result.json")
    names = visual["views"]
    inputs = {f"view_{view:04d}" for view in summary["view_indices"]}
    if set(names) - inputs != {"overview"} or len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("The visualization must cover input views and exactly one overview")
    files = []
    for name in names:
        if config.optimize_physics:
            files.append((name + "_rest.gif", 50, 5000))
        if config.infer_joints:
            for variant in config.joints:
                files.append((f"{name}_motion_{variant}.gif", config.motion_frames, 100 * config.motion_frames))
    if config.optimize_physics:
        physics = read_json(work / "physics/result.json")
        if physics["status"] != "complete" or [view["name"] for view in physics["views"]] != names:
            raise ValueError("Physics and reconstruction render views do not match")
    for filename, count, milliseconds in files:
        with Image.open(scene_dir / filename) as image:
            duration = 0
            for frame in range(image.n_frames):
                image.seek(frame)
                duration += image.info.get("duration", 0)
            if image.n_frames != count or duration != milliseconds:
                raise ValueError(
                    f"{filename}: {image.n_frames} frames/{duration}ms, expected {count}/{milliseconds}"
                )
    pngs = [f"{name}_gt_render.png" if name != "overview" else "overview_render.png" for name in names]
    for filename in pngs:
        with Image.open(scene_dir / filename) as image:
            image.verify()
    truth = (read_json(work / "ground_truth/index.json")
             if config.infer_joints and summary.get("reference_geometry") else {})
    result = {
        "status": "complete",
        "scene_id": summary["scene_id"],
        "input_views": summary["view_indices"],
        "render_views": names,
        "infer_joints": config.infer_joints,
        "optimize_physics": config.optimize_physics,
        "files": [f[0] for f in files] + pngs,
        "gt_annotated_objects": sum(r["status"] == "annotated" for r in truth.values()),
        "gt_unknown_objects": [
            k for k, r in truth.items() if r["status"] != "annotated"
        ],
    }
    write_json(work / "deliverables.json", result)
    return result
