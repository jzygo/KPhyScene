"""Isolated Blender PBR replay; no model or simulator dependencies."""

import json
import os
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multi_view_trellisv2_common.art import _transform

from infer.visualization.motion import art_world_frames, canonical_frame, owner_matrix, phase


def import_asset(path):
    previous = set(bpy.data.objects)
    is_usd = Path(path).suffix.lower() in {".usd", ".usda", ".usdc"}
    if is_usd:
        bpy.ops.wm.usd_import(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    added = set(bpy.data.objects) - previous
    correction = Matrix.Identity(4) if is_usd else Matrix.Rotation(-np.pi / 2, 4, "X")
    for obj in added:
        if obj.parent not in added:
            obj.matrix_world = correction @ obj.matrix_world
    bpy.context.view_layer.update()
    meshes = []
    for obj in added:
        if obj.type != "MESH":
            continue
        # Freeze the import hierarchy into scene-world coordinates once.
        matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        obj.data.transform(matrix)
        obj.data.update()
        meshes.append(obj)
    for obj in added:
        if obj.type != "MESH" and obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    return meshes


def physics_material(objects, mask_id=None, *, background=False, cutaway=False):
    """Match scene_physics/rendering.py's solid colors and matte response."""
    palette = (
        (0.12, 0.49, 0.79), (0.93, 0.43, 0.18), (0.21, 0.70, 0.42),
        (0.66, 0.35, 0.79), (0.85, 0.67, 0.14), (0.18, 0.68, 0.70),
        (0.85, 0.35, 0.48),
    )
    if background:
        color = (0.28, 0.32, 0.37) if cutaway else (0.42, 0.45, 0.48)
    else:
        color = palette[int(mask_id) % len(palette)]
    name = f"PhysicsGIF_{color}"
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1.0)
        shader.inputs["Metallic"].default_value = 0.0
        shader.inputs["Roughness"].default_value = 0.85
        material.diffuse_color = (*color, 1.0)
    for obj in objects:
        obj.data.materials.clear()
        obj.data.materials.append(material)
        obj.data.polygons.foreach_set(
            "material_index", np.zeros(len(obj.data.polygons), dtype=np.int32)
        )


def bind(row, no_mat=False):
    objects = import_asset(row.get("asset", row.get("glb")))
    if no_mat:
        physics_material(objects, row["mask_id"])
    delta = np.asarray(row.get("delta_world", np.eye(4)))
    pack = None
    rig = None
    frame = np.asarray(row.get("asset_from_local", np.eye(4)))
    if row.get("rig"):
        with np.load(row["rig"], allow_pickle=False) as archive:
            pack = {k: archive[k] for k in archive.files}
        if row.get("surface"):
            with np.load(row["surface"], allow_pickle=False) as archive:
                pack.update({k: archive[k] for k in archive.files})
        rig = {
            k.removeprefix("rig_"): v for k, v in pack.items() if k.startswith("rig_")
        }
        frame = pack["asset_from_local"]
    unique = np.unique(pack["face_owner"]) if pack is not None else np.array([-1])
    tree = None
    if pack is not None and len(unique) > 1:
        centers = _transform(pack["vertices"][pack["faces"]].mean(1), frame)
        tree = KDTree(len(centers))
        for i, point in enumerate(centers):
            tree.insert(point, i)
        tree.balance()
    parts = []
    bindings = []
    for obj in objects:
        if tree is None:
            labels = np.full(len(obj.data.polygons), int(unique[0]), np.int64)
        else:
            vertices = np.empty(len(obj.data.vertices) * 3, np.float32)
            obj.data.vertices.foreach_get("co", vertices)
            vertices = vertices.reshape(-1, 3)
            # Fetch topology once. Computing a tiny NumPy mean inside a
            # Python loop for every polygon dominates large-mesh binding.
            loop_vertices = np.empty(len(obj.data.loops), np.int32)
            starts = np.empty(len(obj.data.polygons), np.int32)
            counts = np.empty(len(obj.data.polygons), np.int32)
            obj.data.loops.foreach_get("vertex_index", loop_vertices)
            obj.data.polygons.foreach_get("loop_start", starts)
            obj.data.polygons.foreach_get("loop_total", counts)
            centers = np.empty((len(counts), 3), np.float32)
            for count in np.unique(counts):
                selected = np.flatnonzero(counts == count)
                indices = starts[selected, None] + np.arange(count)
                # Keep NumPy mean's exact per-polygon summation order.
                centers[selected] = vertices[loop_vertices[indices]].mean(axis=1)
            labels = np.empty(len(obj.data.polygons), np.int64)
            for index, center in enumerate(centers):
                _, i, _ = tree.find(center)
                labels[index] = pack["face_owner"][i]
        owners = np.unique(labels)
        # Keep UVs/materials and create a rigid draw object per direct owner.
        # Instance matrices animate these surfaces; the triangle BVH stays
        # constant instead of re-uploading millions of vertices each frame.
        for owner in owners:
            if len(owners) == 1:
                part = obj
            else:
                part = obj.copy()
                part.data = obj.data.copy()
                part.name = f"{obj.name}_owner_{owner}"
                bpy.context.scene.collection.objects.link(part)
                bm = bmesh.new()
                bm.from_mesh(part.data)
                bm.faces.ensure_lookup_table()
                bmesh.ops.delete(
                    bm,
                    geom=[face for face in bm.faces if labels[face.index] != owner],
                    context="FACES",
                )
                bm.to_mesh(part.data)
                bm.free()
            parts.append(part)
            if owner == -1 and not row.get("object_id"):
                part.matrix_world = Matrix(delta.tolist())
            else:
                bindings.append(
                    (part, int(owner), rig, frame, np.linalg.inv(frame), delta, row.get("object_id"))
                )
        if len(owners) > 1:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
    print(f"BOUND mask={row['mask_id']} parts={len(parts)}", flush=True)
    return parts, bindings


def set_phase(bindings, value, scene_frames):
    cache = {}
    for obj, owner, rig, frame, inverse_frame, delta, object_id in bindings:
        key = (id(rig), owner)
        if key not in cache:
            cache[key] = owner_matrix(rig, owner, value)
        asset = scene_frames.get(object_id, frame)
        matrix = delta @ asset @ cache[key] @ inverse_frame
        obj.matrix_world = Matrix(matrix.tolist())


def configure_camera(scene, view, camera):
    width, height = view["width"], view["height"]
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    k = np.asarray(view["intrinsic"])
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    data = camera.data
    data.lens = 50.0
    data.sensor_width = 50.0 * width / fx
    data.sensor_fit = "HORIZONTAL"
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = fx / fy
    data.shift_x = (width / 2 - cx) / width
    data.shift_y = (cy - height / 2) / width
    camera.matrix_world = Matrix(view["matrix"])


def add_camera_light(scene, camera, request):
    """Soft light inside the room; exterior sun/world cannot cross closed walls.

    Use the same neutral illumination for GT and prediction, with no automatic
    exposure or material changes. The emitting plane is at the optical centre
    and faces local -Z (the camera's viewing direction).
    """
    data = bpy.data.lights.new("InteriorCameraFill", "AREA")
    data.energy = request.get("camera_light_power", 60.0)
    data.shape = "DISK"
    data.size = request.get("camera_light_size", 1.5)
    obj = bpy.data.objects.new("InteriorCameraFill", data)
    scene.collection.objects.link(obj)
    obj.parent = camera
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    return obj


def run(request):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    enabled = []
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
        if device.use:
            enabled.append(device.id)
    if len(enabled) != 1:
        raise RuntimeError(
            f"Expected exactly one CUDA-visible OptiX GPU, got {enabled}"
        )
    print(f"RENDER_DEVICE {enabled[0]}", flush=True)
    scene.cycles.device = "GPU"
    scene.cycles.samples = request["blender_samples"]
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    world = bpy.data.worlds.new("ShowcaseWorld")
    world.use_nodes = True
    scene.world = world
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.8,
        0.8,
        0.8,
        1,
    )
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7
    for name, rotation, energy in [
        ("Key", (25, -30, -25), 2.0),
        ("Fill", (-35, 20, 130), 0.6),
    ]:
        data = bpy.data.lights.new(name, "SUN")
        data.energy = energy
        data.angle = np.deg2rad(12)
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.rotation_euler = np.deg2rad(rotation)
    data = bpy.data.cameras.new("ShowcaseCamera")
    camera = bpy.data.objects.new("ShowcaseCamera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    data.clip_start = 0.01
    data.clip_end = 10000
    add_camera_light(scene, camera, request)
    architecture = []
    for row in request["architecture"]:
        architecture.append((row, import_asset(row.get("asset", row.get("glb")))))
    for key, rows in request["variants"].items():
        objects = []
        bindings = []
        for row in rows:
            new, bound = bind(row, no_mat=request.get("no_mat", False))
            objects.extend(new)
            bindings.extend(bound)
        for view in request["views"]:
            configure_camera(scene, view, camera)
            for row, items in architecture:
                if request.get("no_mat"):
                    physics_material(items, background=True, cutaway=view["cutaway"])
                # Same floor-only cutaway policy as physics overview.
                for obj in items:
                    obj.hide_render = bool(
                        view["cutaway"] and row.get("category") != "floor"
                    )
            for index in range(request["motion_frames"]):
                target = (
                    Path(request["frames"]) / view["name"] / key / f"{index:04d}.png"
                )
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source_index = canonical_frame(index, request["motion_frames"])
                if source_index != index:
                    source = target.with_name(f"{source_index:04d}.png")
                    try:
                        os.link(source, target)
                    except OSError:
                        shutil.copyfile(source, target)
                    print(f"REUSE_FRAME {key} {view['name']} {index} <- {source_index}", flush=True)
                    continue
                value = phase(index, request["motion_frames"])
                frames = (
                    art_world_frames(request["scene_motion"], value)
                    if key == "gt" and request.get("scene_motion")
                    else {}
                )
                set_phase(bindings, value, frames)
                scene.render.filepath = str(target)
                bpy.ops.render.render(write_still=True)
                print(f"FRAME {key} {view['name']} {index}", flush=True)
        for obj in objects:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
    print("SHOWCASE_RENDER_COMPLETE", flush=True)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text()))
