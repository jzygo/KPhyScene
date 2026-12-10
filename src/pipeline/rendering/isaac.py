"""Isaac Sim subprocess: import the generated GLB and rerender selected views."""

from __future__ import annotations

import argparse
import asyncio
import colorsys
import json
import os
import sys
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _gpu_ordinals(physical_gpu: int) -> tuple[int, int]:
    from pipeline.rendering.runtime import gpu_ordinals

    return gpu_ordinals(physical_gpu)


def _quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a normalized WXYZ quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif axis == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray([w, x, y, z], dtype=np.float64)
    return quaternion / max(float(np.linalg.norm(quaternion)), 1.0e-12)


async def _convert_glb(source: Path, destination: Path) -> None:
    import omni.kit.asset_converter

    context = omni.kit.asset_converter.AssetConverterContext()
    context.ignore_materials = False
    context.ignore_animations = True
    context.ignore_camera = True
    context.use_meter_as_world_unit = True
    context.create_world_as_default_root_prim = True
    context.embed_textures = True
    manager = omni.kit.asset_converter.get_instance()
    task = manager.create_converter_task(
        str(source), str(destination), None, context
    )
    success = await task.wait_until_finished()
    if not success:
        raise RuntimeError(f"Isaac asset converter failed: {source} -> {destination}")


def _camera_to_world_usd(camera: dict[str, Any], subset: str) -> np.ndarray:
    """Return camera-to-world with USD camera axes (+Y up, -Z view)."""

    from pipeline.rendering.camera import camera_to_world_render

    return camera_to_world_render(camera, subset)


def _save_comparison(
    source: Path,
    rendered: Path,
    destination: Path,
    *,
    render_label: str = "Isaac Sim reconstruction",
    mask: Any | None = None,
) -> None:
    from PIL import Image, ImageDraw

    selected = Image.open(source).convert("RGB")
    result = Image.open(rendered).convert("RGB")
    if result.size != selected.size:
        result = result.resize(selected.size, Image.Resampling.LANCZOS)

    mask_image = None
    if mask is not None:
        mask_value = mask
        if isinstance(mask, (str, Path)):
            with Path(mask).open("rb") as handle:
                mask_value = np.load(handle, allow_pickle=False)
        mask_array = np.asarray(mask_value)
        if mask_array.ndim != 2:
            raise ValueError(
                f"instance mask must have shape [H,W], got {mask_array.shape}"
            )
        # Instance IDs are integer labels. Keep them exact while converting
        # unusual cached dtypes to a format PIL can resize with NEAREST.
        mask_array = mask_array.astype(np.int64, copy=False)
        if tuple(mask_array.shape[::-1]) != tuple(selected.size):
            mask_image = Image.fromarray(
                mask_array.astype(np.int32, copy=False), mode="I"
            ).resize(selected.size, Image.Resampling.NEAREST)
            mask_array = np.asarray(mask_image, dtype=np.int64)
        height, width = mask_array.shape
        colors = np.zeros((height, width, 3), dtype=np.uint8)
        colors[...] = (24, 24, 24)
        labels = [int(label) for label in np.unique(mask_array) if int(label) != 0]
        for label in labels:
            # Golden-ratio hue spacing gives stable, distinct colors even for
            # sparse/non-contiguous dataset mask IDs.
            hue = (float(label) * 0.618033988749895) % 1.0
            color = tuple(
                int(round(channel * 255.0))
                for channel in colorsys.hsv_to_rgb(hue, 0.68, 0.96)
            )
            colors[mask_array == label] = color
        mask_image = Image.fromarray(colors, mode="RGB")
        mask_draw = ImageDraw.Draw(mask_image)
        for label in labels:
            ys, xs = np.nonzero(mask_array == label)
            if not len(xs):
                continue
            center_x = int(round(float(xs.mean())))
            center_y = int(round(float(ys.mean())))
            mask_draw.text(
                (center_x, center_y),
                str(label),
                fill="white",
                stroke_width=2,
                stroke_fill="black",
                anchor="mm",
            )

    label_height = 28
    panel_count = 3 if mask_image is not None else 2
    canvas = Image.new(
        "RGB",
        (selected.width * panel_count, selected.height + label_height),
        (20, 20, 20),
    )
    canvas.paste(selected, (0, label_height))
    canvas.paste(result, (selected.width, label_height))
    if mask_image is not None:
        canvas.paste(mask_image, (selected.width * 2, label_height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "selected RGB", fill="white")
    draw.text((selected.width + 8, 7), render_label, fill="white")
    if mask_image is not None:
        draw.text(
            (selected.width * 2 + 8, 7),
            "instance mask / region ID",
            fill="white",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def render(
    manifest_path: str | Path, *, gpu_override: int | None = None,
    close_app: bool = True,
) -> None:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    if not frames:
        raise ValueError("render manifest contains no cameras")
    first_resolution = frames[0]["camera"]["resolution"]
    width, height = int(first_resolution[0]), int(first_resolution[1])
    render_config = manifest["render"]
    physical_gpu = int(
        gpu_override
        if gpu_override is not None
        else render_config.get("physical_gpu", 0)
    )

    from pipeline.rendering.runtime import isaac_environment

    # Configure direct python.sh invocations as well as pipeline workers.
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    runtime = isaac_environment()
    for name in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        if name in runtime:
            os.environ[name] = runtime[name]
    isaac_gpu, physics_gpu = _gpu_ordinals(physical_gpu)
    print(
        f"[isaac-renderer] physical_gpu={physical_gpu} vulkan_gpu={isaac_gpu} "
        f"icd={os.environ.get('VK_DRIVER_FILES') or os.environ.get('VK_ICD_FILENAMES')}",
        flush=True,
    )

    from isaacsim import SimulationApp

    app = SimulationApp(
        launch_config={
            "headless": True,
            "renderer": str(render_config.get("renderer", "RayTracedLighting")),
            "width": width,
            "height": height,
            "active_gpu": isaac_gpu,
            "physics_gpu": physics_gpu,
            "multi_gpu": False,
            "max_gpu_count": 1,
            "fast_shutdown": False,
            "extra_args": [
                "--/renderer/multiGpu/autoEnable=0",
                "--/renderer/multiGpu/enabled=0",
            ],
        }
    )
    render_directory = TemporaryDirectory(prefix="pipeline-render-")
    try:
        import omni.timeline
        import omni.usd
        from isaacsim.core.utils.extensions import enable_extension
        from pxr import Usd, UsdGeom, UsdLux

        enable_extension("omni.kit.asset_converter")
        enable_extension("isaacsim.sensors.camera")
        for _ in range(4):
            app.update()

        source_glb = Path(manifest["scene_glb"]).resolve()
        destination_usd = Path(render_directory.name) / source_glb.with_suffix(".usd").name
        asyncio.get_event_loop().run_until_complete(
            _convert_glb(source_glb, destination_usd)
        )
        asset_stage = Usd.Stage.Open(str(destination_usd))
        if asset_stage is None:
            raise RuntimeError(f"could not open converted USD: {destination_usd}")
        if not asset_stage.GetDefaultPrim():
            roots = list(asset_stage.GetPseudoRoot().GetChildren())
            if not roots:
                raise RuntimeError(f"converted USD has no root prim: {destination_usd}")
            asset_stage.SetDefaultPrim(roots[0])
        # Pipeline GLBs carry numeric Z-up world coordinates; the converter
        # preserves those values but otherwise labels the USD with glTF's Y-up.
        UsdGeom.SetStageUpAxis(asset_stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(asset_stage, 1.0)
        asset_stage.GetRootLayer().Save()

        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        reconstruction = UsdGeom.Xform.Define(stage, "/World/Reconstruction")
        reconstruction.GetPrim().GetReferences().AddReference(str(destination_usd))
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(float(render_config.get("dome_intensity", 1000.0)))
        dome.CreateExposureAttr(0.0)
        from pipeline.rendering.runtime import STUDIO_LIGHTS
        from pxr import Gf

        for name, rotation, setting, default in STUDIO_LIGHTS:
            intensity = float(render_config.get(setting, default))
            if intensity <= 0:
                continue
            light = UsdLux.DistantLight.Define(stage, f"/World/{name}Light")
            light.CreateIntensityAttr(1000.0 * intensity)
            light.CreateAngleAttr(12.0)
            UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(*rotation))

        from isaacsim.sensors.camera import Camera

        camera = Camera(
            prim_path="/World/RenderCamera",
            resolution=(width, height),
            frequency=30,
        )
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        timeline.commit()
        camera.initialize()
        camera.set_clipping_range(0.01, 10000.0)
        camera.set_focus_distance(1000.0)
        camera.set_lens_aperture(0.0)
        deadline = time.monotonic() + 120.0
        while omni.usd.get_context().get_stage_loading_status()[2] > 0:
            if time.monotonic() > deadline:
                raise RuntimeError("USD scene loading did not finish within 120 seconds")
            app.update()
        for _ in range(int(render_config.get("warmup_frames", 8))):
            app.update()

        rendered_dir = Path(manifest["rendered_rgb_dir"])
        rendered_dir.mkdir(parents=True, exist_ok=True)
        subset = str(manifest["subset"])
        for frame in frames:
            camera_record = frame["camera"]
            resolution = tuple(int(value) for value in camera_record["resolution"])
            if resolution != (width, height):
                raise ValueError("all selected cameras must share one resolution")
            matrix = _camera_to_world_usd(camera_record, subset)
            camera.set_world_pose(
                position=matrix[:3, 3],
                orientation=_quaternion_wxyz(matrix[:3, :3]),
                camera_axes="usd",
            )
            intrinsic = np.asarray(camera_record["intrinsic"], dtype=np.float64)
            fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
            cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
            focal_length_m = float(render_config.get("focal_length_m", 0.05))
            camera.set_focal_length(focal_length_m)
            camera.set_horizontal_aperture(focal_length_m * width / fx)
            camera.set_vertical_aperture(focal_length_m * height / fy)
            camera.set_opencv_pinhole_properties(
                cx=cx,
                cy=cy,
                fx=fx,
                fy=fy,
                pinhole=[0.0] * 12,
            )
            # A few app.update() calls can still return the previous camera's
            # background frame while RTX is loading geometry/materials. The
            # synchronous capture barrier waits for this pose's render product.
            import omni.replicator.core as rep

            rep.orchestrator.step(
                rt_subframes=max(4, int(render_config.get("frames_per_view", 4))),
                delta_time=0.0, pause_timeline=False,
            )
            image = camera.get_rgb()
            if image is None or np.asarray(image).shape != (height, width, 3):
                raise RuntimeError("Isaac camera returned no valid RGB frame")
            view_index = int(frame["view_index"])
            rendered_path = rendered_dir / f"view_{view_index:04d}.png"
            from PIL import Image

            Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
                rendered_path
            )
            print(f"[isaac-renderer] saved {rendered_path}", flush=True)
        timeline.stop()
    except BaseException:
        # Some Kit releases terminate during close(); preserve the real
        # rendering error before shutdown can mask it with a timeout.
        traceback.print_exc()
        raise
    finally:
        render_directory.cleanup()
        if close_app:
            app.close(wait_for_replicator=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()
    render(args.manifest, gpu_override=args.gpu, close_app=False)


if __name__ == "__main__":
    # Images are synchronously saved and the temporary USD is removed before
    # exiting. Kit 6.0 can deadlock in native teardown (both close() and
    # interpreter finalization). Let process exit release native/GPU resources;
    # imported callers can still use render(close_app=True) for normal cleanup.
    exit_code = 0
    try:
        main()
    except SystemExit as error:
        exit_code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
