"""Isaac RTX replay: paired recorded trajectories, exactly five seconds/GIF."""

import json
from pathlib import Path
import numpy as np


def render(request_path, app):
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.sensors.camera")
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
    from PIL import Image, ImageDraw, ImageFont
    from pipeline.rendering.isaac import _quaternion_wxyz

    request = json.loads(request_path.read_text())
    destination = Path(request["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    meshes = []
    for filename in request["meshes"]:
        with np.load(filename) as npz:
            meshes.append({k: npz[k] for k in npz.files})
    trajectories = {}
    for variant, path in request["trajectories"].items():
        with np.load(path) as npz:
            trajectories[variant] = {k: npz[k] for k in npz.files}
    with np.load(request["architecture"]) as npz:
        architecture = {k: npz[k] for k in npz.files}
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def mesh(path, vertices, faces, color):
        prim = UsdGeom.Mesh.Define(stage, path)
        prim.CreatePointsAttr(np.asarray(vertices, np.float32).tolist())
        prim.CreateFaceVertexCountsAttr([3] * len(faces))
        prim.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
        prim.CreateSubdivisionSchemeAttr("none")
        prim.CreateDoubleSidedAttr(True)
        material = UsdShade.Material.Define(stage, path + "_material")
        shader = UsdShade.Shader.Define(stage, path + "_material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)
        return prim

    arch_prim = mesh(
        "/World/Architecture",
        architecture["vertices"],
        architecture["faces"],
        (0.42, 0.45, 0.48),
    )
    tri = architecture["vertices"][architecture["faces"]]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    z = tri[:, :, 2].mean(1)
    flat = (abs(cross[:, 2]) > 0.98 * area) & (area > 1.0e-12)
    bins = np.round(z / 0.005).astype(int)
    levels = [
        (area[flat & (bins == b)].sum(), z[flat & (bins == b)].mean())
        for b in np.unique(bins[flat])
        if z[flat & (bins == b)].mean() < np.median(z)
    ]
    floor = max(levels)[1] if levels else architecture["vertices"][:, 2].min()
    floor_prim = mesh(
        "/World/CutawayFloor",
        architecture["vertices"],
        architecture["faces"][z <= floor + 0.03],
        (0.28, 0.32, 0.37),
    )
    palette = [
        (0.12, 0.49, 0.79),
        (0.93, 0.43, 0.18),
        (0.21, 0.70, 0.42),
        (0.66, 0.35, 0.79),
        (0.85, 0.67, 0.14),
        (0.18, 0.68, 0.70),
        (0.85, 0.35, 0.48),
    ]
    ops = []
    for i, (data, row) in enumerate(zip(meshes, request["records"])):
        root = UsdGeom.Xform.Define(stage, f"/World/Body{i}")
        ops.append((root.AddTranslateOp(), root.AddOrientOp()))
        center = (data["vertices"].min(0) + data["vertices"].max(0)) / 2
        data["local"] = data["vertices"] - center
        color = (
            (0.45, 0.48, 0.52)
            if row.get("auxiliary")
            else palette[int(row["mask_id"]) % len(palette)]
        )
        mesh(f"/World/Body{i}/Mesh", data["local"], data["faces"], color)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(650.0)
    light = UsdLux.DistantLight.Define(stage, "/World/Sun")
    light.CreateIntensityAttr(1000.0)
    light.CreateAngleAttr(10.0)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(25, -35, -30))
    width, height = request["views"][0]["width"], request["views"][0]["height"]
    camera = Camera(prim_path="/World/Camera", resolution=(width, height), frequency=10)
    timeline.play()
    timeline.commit()
    camera.initialize()
    camera.set_clipping_range(0.01, 10000.0)
    camera.set_focus_distance(1000.0)
    camera.set_lens_aperture(0.0)
    # Indoor geometry occludes the sun/dome. Follow the camera inside the room
    # with the same soft, neutral fill for both recorded trajectories.
    fill = UsdLux.DiskLight.Define(stage, "/World/Camera/InteriorFill")
    fill.CreateIntensityAttr(5000.0)
    fill.CreateRadiusAttr(0.5)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    def set_pose(trajectory, sample):
        for i, (translate, rotate) in enumerate(ops):
            translate.Set(Gf.Vec3d(*trajectory["positions"][sample, i]))
            q = trajectory["quaternions_wxyz"][sample, i]
            rotate.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*q[1:])))

    for view in request["views"]:
        pose = np.asarray(view["matrix"])
        k = np.asarray(view["intrinsic"])
        camera.set_world_pose(
            position=pose[:3, 3],
            orientation=_quaternion_wxyz(pose[:3, :3]),
            camera_axes="usd",
        )
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        camera.set_focal_length(0.05)
        camera.set_horizontal_aperture(0.05 * width / fx)
        camera.set_vertical_aperture(0.05 * height / fy)
        camera.set_opencv_pinhole_properties(
            cx=cx, cy=cy, fx=fx, fy=fy, pinhole=[0.0] * 12
        )
        arch_prim.GetVisibilityAttr().Set(
            "invisible" if view["cutaway"] else "inherited"
        )
        floor_prim.GetVisibilityAttr().Set(
            "inherited" if view["cutaway"] else "invisible"
        )
        images = []
        for variant in ["baseline", "optimized"]:
            trajectory = trajectories[variant]
            for i, data in enumerate(meshes):
                prim = UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/Body{i}/Mesh"))
                prim.GetPointsAttr().Set(
                    (data["local"] * request["scales"][variant][i])
                    .astype(np.float32)
                    .tolist()
                )
            set_pose(trajectory, 0)
            for _ in range(12):
                app.update()
            frames = []
            # 50 frames x 100 ms = exactly 5 s, no held first/last frame.
            for t in np.arange(50) / 10.0:
                sample = int(np.argmin(abs(trajectory["times"] - t)))
                set_pose(trajectory, sample)
                rep.orchestrator.step(
                    rt_subframes=4, delta_time=0.1, pause_timeline=False
                )
                rgb = np.asarray(camera.get_rgb(), dtype=np.uint8)
                if rgb.shape != (height, width, 3):
                    raise RuntimeError(f"Invalid camera frame: {rgb.shape}")
                frames.append(Image.fromarray(rgb.copy()))
            images.append(frames)
        combined = []
        for index, (left, right) in enumerate(zip(*images)):
            frame = Image.new("RGB", (2 * width, height + 76), (24, 28, 35))
            frame.paste(left, (0, 48))
            frame.paste(right, (width, 48))
            draw = ImageDraw.Draw(frame)
            draw.text(
                (8, 3),
                f"{request['scene_id']} | {view['name']} | t={index / 10:.1f}s",
                font=font,
                fill="white",
            )
            draw.text(
                (8, 26),
                "Baseline: shared preparation, no physics optimization",
                font=font,
                fill="white",
            )
            draw.text(
                (width + 8, 26),
                "Optimized: support placement + bounded settling",
                font=font,
                fill="white",
            )
            footer = f"Same objects/mounts: {request['mounted']} fixed, {request['recovered']} recovered, {request['excluded']} excluded."
            if view["cutaway"]:
                footer += " Cutaway; full room collisions."
            draw.text((8, height + 53), footer, font=font, fill="white")
            combined.append(frame)
        path = destination / f"{view['name']}.gif"
        temporary = path.with_suffix(".gif.tmp")
        combined[0].save(
            temporary,
            format="GIF",
            save_all=True,
            append_images=combined[1:],
            duration=100,
            loop=0,
            optimize=True,
        )
        temporary.replace(path)
        print(f"GIF {path} 50 frames, 5000 ms", flush=True)
    timeline.stop()
