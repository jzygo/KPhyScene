"""Blender subprocess for one complete-room, missing-frame RGB batch.

The training-side cache owns locks and atomic commits. This worker only writes
inside its supplied staging directory and never edits source scene manifests.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def _load_renderer(path: str):
    spec = importlib.util.spec_from_file_location("stage3_room_renderer", path)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    return renderer


def _set_camera(camera, record, bpy, Matrix):
    width, height = record["resolution"]
    intrinsic = record["intrinsic"]
    fx, fy, cx, cy = intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2]
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    ratio = fx / fy
    scene.render.pixel_aspect_x = max(1.0, 1.0 / ratio)
    scene.render.pixel_aspect_y = max(1.0, ratio)
    data = camera.data
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = fx * data.sensor_width / width
    data.shift_x = (width * 0.5 - cx) / width
    data.shift_y = (cy - height * 0.5) * ratio / width
    data.clip_start, data.clip_end = record["clip"]
    camera.matrix_world = Matrix(record["camera_to_world"])
    bpy.context.view_layer.update()
    projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=height,
                                          scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y)
    measured = [float(projection[0][0]) * width * .5, float(projection[1][1]) * height * .5,
                (1.0 - float(projection[0][2])) * width * .5, (1.0 + float(projection[1][2])) * height * .5]
    expected = [fx, fy, cx, cy]
    if max(abs(a - b) for a, b in zip(measured, expected)) > 1e-3:
        raise ValueError(f"Blender camera intrinsic replay failed: {measured} != {expected}")
    return measured


def _apply_lighting(settings, bpy):
    # Legacy add_lighting restores complete positions/colors/sizes. These
    # recorded values can be replayed exactly instead of recomputing rounded
    # values from the imported bounding boxes.
    if "world_strength" in settings:
        bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = float(settings["world_strength"])
    if "area_energy_watts" in settings:
        bpy.data.lights["KeyArea"].energy = float(settings["area_energy_watts"])
    if "fixture_count" in settings:
        count = sum(light.name.startswith("CeilingFixture_") for light in bpy.data.lights)
        if count != int(settings["fixture_count"]):
            raise ValueError(f"complete-room lighting fixture count changed: {count} != {settings['fixture_count']}")


def render(request: dict) -> None:
    import bpy
    from mathutils import Matrix

    started = time.monotonic()
    renderer = _load_renderer(request["legacy_renderer"])
    renderer.reset_scene()
    imported = renderer.import_cached_layout_scene(Path(request["scene_manifest"]))
    meshes, _ = renderer.assign_pass_indices()
    lower, upper = renderer.scene_bounds(meshes)
    flipped = renderer.orient_room_surfaces(meshes, lower, upper)
    # Repaired GLBs already contain the shared RGB/GT PBR contract. In
    # particular, never run legacy improve_materials here: it overrides MR
    # and adds procedural bump/emission absent from the six-channel target.
    lighting = renderer.add_lighting(lower, upper, meshes)
    camera_data = bpy.data.cameras.new("Stage3CacheCamera")
    camera = bpy.data.objects.new("Stage3CacheCamera", camera_data)
    bpy.context.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    print(json.dumps({"phase": "room_imported", "source": imported, "seconds": time.monotonic() - started}), flush=True)
    setup_key = None
    for frame in request["frames"]:
        frame_start = time.monotonic()
        settings = frame["render_settings"]
        next_key = (settings["profile"], settings["samples"], settings["fast_backend"])
        if next_key != setup_key:
            # Supplying an explicit backend must also override quality's usual
            # choice; profile still controls the bounce/adaptive defaults.
            profile = settings["profile"] if settings["fast_backend"] == "cycles" else "fast"
            renderer.setup_scene(frame["camera"]["resolution"][0], profile,
                                 int(settings["samples"]), settings["fast_backend"])
            setup_key = next_key
        scene = bpy.context.scene
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(request.get("threads", 8))
        if scene.render.engine == "CYCLES":
            scene.render.use_persistent_data = True
            scene.cycles.device = request["device"]
            scene.cycles.seed = int(settings["sampling_seed"]) % 2_147_483_647
            scene.cycles.use_animated_seed = False
            scene.cycles.use_denoising = bool(settings.get("denoising", True))
            # CPU smoke tests use OIDN; GPU production preserves the recorded
            # denoiser when available on the explicitly selected device.
            if request["device"] == "CPU":
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            elif settings.get("denoiser"):
                scene.cycles.denoiser = settings["denoiser"]
            enabled_devices = [device.id for device in bpy.context.preferences.addons["cycles"].preferences.devices
                               if device.use and device.type != "CPU"]
            if request["device"] == "GPU" and not enabled_devices:
                raise RuntimeError("RGB rendering requested a GPU, but Blender cannot access a selected Cycles device")
            if request["device"] == "GPU" and len(enabled_devices) != 1:
                raise RuntimeError(f"expected exactly one selected Cycles GPU, got {enabled_devices}")
        else:
            enabled_devices = []
        for field in ("view_transform", "look", "exposure", "gamma"):
            if field in settings:
                setattr(scene.view_settings, field, settings[field])
        _apply_lighting(frame["lighting_settings"], bpy)
        measured = _set_camera(camera, frame["camera"], bpy, Matrix)
        scene.frame_set(int(frame["view_index"]) + 1)
        # Replay the historical effective exposure. Re-metering after material
        # repair would confound the material change with a new exposure change.
        output = Path(frame["output_path"])
        scene.render.filepath = str(output)
        bpy.ops.render.render(write_still=True)
        metadata = {"view_index": frame["view_index"], "camera_intrinsics_verified": measured,
                    "effective_exposure": float(scene.view_settings.exposure),
                    "material_recipe": "repaired_asset_only_no_legacy_overrides",
                    "room_models": imported["model_count"], "room_meshes": len(meshes),
                    "flipped_room_surfaces": flipped, "lighting": lighting,
                    "blender_version": bpy.app.version_string,
                    "cycles_devices": enabled_devices,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "device": request["device"], "persistent_data": scene.render.use_persistent_data,
                    "render_seconds": time.monotonic() - frame_start}
        output.with_name("render.json").write_text(json.dumps(metadata))
        print(json.dumps({"phase": "frame_complete", **metadata}), flush=True)
    print(json.dumps({"phase": "complete", "frames": len(request["frames"]),
                      "seconds": time.monotonic() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    render(json.loads(args.request.read_text()))


if __name__ == "__main__":
    main()
