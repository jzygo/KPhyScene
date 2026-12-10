"""Blender subprocess renderer used when Isaac's Vulkan backend is unavailable."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def _script_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(arguments)


def _camera_to_world_blender(camera: dict, subset: str) -> np.ndarray:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from pipeline.rendering.camera import camera_to_world_render

    return camera_to_world_render(camera, subset)


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def _configure_scene(width: int, height: int, dome_intensity: float) -> bpy.types.Scene:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = int(
        max(1, bpy.context.scene.get("pipeline_blender_samples", 8))
    )
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = scene.world or bpy.data.worlds.new("RenderWorld")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    # Isaac DomeLight intensity 1000 is approximately a neutral studio world.
    background.inputs["Strength"].default_value = max(0.05, dome_intensity / 1000.0)
    return scene


def _add_studio_lights(scene, render_config: dict) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from pipeline.rendering.runtime import STUDIO_LIGHTS

    for name, rotation, setting, default in STUDIO_LIGHTS:
        energy = float(render_config.get(setting, default))
        if energy <= 0:
            continue
        light = bpy.data.lights.new(f"Pipeline{name}", type="SUN")
        light.energy = energy
        light.angle = math.radians(12.0)
        obj = bpy.data.objects.new(light.name, light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = tuple(math.radians(value) for value in rotation)


def render(manifest_path: str | Path) -> None:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    if not frames:
        raise ValueError("render manifest contains no cameras")
    width, height = (int(value) for value in frames[0]["camera"]["resolution"])
    render_config = manifest["render"]

    _clear_scene()
    bpy.context.scene["pipeline_blender_samples"] = int(
        render_config.get("blender_samples", 8)
    )
    scene = _configure_scene(
        width, height, float(render_config.get("dome_intensity", 1000.0))
    )
    bpy.ops.import_scene.gltf(filepath=str(Path(manifest["scene_glb"]).resolve()))
    # Trimesh writes glTF in its required Y-up frame. Blender's importer keeps
    # that basis on the imported roots, while the pipeline cameras/world data
    # are Z-up. Rotate the complete imported hierarchy back to pipeline world.
    gltf_to_pipeline = Matrix.Rotation(-0.5 * math.pi, 4, "X")
    for item in [candidate for candidate in scene.objects if candidate.parent is None]:
        item.matrix_world = gltf_to_pipeline @ item.matrix_world
    bpy.context.view_layer.update()
    _add_studio_lights(scene, render_config)
    mesh_objects = [item for item in scene.objects if item.type == "MESH"]
    world_corners = [
        item.matrix_world @ Vector(corner)
        for item in mesh_objects
        for corner in item.bound_box
    ]
    if not world_corners:
        raise RuntimeError("imported GLB contains no mesh objects")
    bounds_min = [min(point[axis] for point in world_corners) for axis in range(3)]
    bounds_max = [max(point[axis] for point in world_corners) for axis in range(3)]
    print(
        f"[blender-renderer] meshes={len(mesh_objects)} "
        f"bounds_min={bounds_min} bounds_max={bounds_max}",
        flush=True,
    )

    camera_data = bpy.data.cameras.new("RenderCamera")
    camera_object = bpy.data.objects.new("RenderCamera", camera_data)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.clip_start = 0.01
    camera_data.clip_end = 10000.0

    rendered_dir = Path(manifest["rendered_rgb_dir"])
    rendered_dir.mkdir(parents=True, exist_ok=True)
    subset = str(manifest["subset"])
    focal_length_mm = 1000.0 * float(render_config.get("focal_length_m", 0.05))
    for frame in frames:
        camera = frame["camera"]
        resolution = tuple(int(value) for value in camera["resolution"])
        if resolution != (width, height):
            raise ValueError("all selected cameras must share one resolution")
        intrinsic = np.asarray(camera["intrinsic"], dtype=np.float64)
        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        camera_data.lens = focal_length_mm
        camera_data.sensor_width = focal_length_mm * width / fx
        # Encode small fx/fy differences through pixel aspect rather than
        # silently forcing square pixels.
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = fx / fy
        camera_data.shift_x = (0.5 * width - cx) / width
        camera_data.shift_y = (cy - 0.5 * height) / height
        world_from_camera = _camera_to_world_blender(camera, subset)
        camera_object.matrix_world = Matrix(world_from_camera.tolist())
        camera_forward = camera_object.matrix_world.to_3x3() @ Vector((0, 0, -1))
        print(
            f"[blender-renderer] view={int(frame['view_index'])} "
            f"position={list(camera_object.matrix_world.translation)} "
            f"forward={list(camera_forward)}",
            flush=True,
        )
        view_index = int(frame["view_index"])
        scene.render.filepath = str(rendered_dir / f"view_{view_index:04d}.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    args = _script_args()
    render(args.manifest)


if __name__ == "__main__":
    main()
