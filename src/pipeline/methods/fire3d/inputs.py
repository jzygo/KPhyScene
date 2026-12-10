"""Convert shared RGB/depth observations to Fire3D's organized point lattice."""
import cv2
import numpy as np
from PIL import Image
import trimesh
from multi_view_trellisv2_common.coordinate_adapter import camera_to_world_opencv
from pipeline.runtime.io import _json_dump as write_json


def native_dataset(view_count):
    """Select the official input adapter; the pipeline subset stays unchanged."""
    return "single_image" if view_count == 1 else "scannetpp"


def export_prediction(rgb, prediction, dest, world_from_first):
    h, w = rgb.shape[:2]
    depth = prediction["depth"][0]
    relative = prediction["camera_from_first"][0].astype(np.float64)
    k = prediction["intrinsics"][0].astype(np.float64).copy()
    dh, dw = depth.shape
    k[0] *= w/dw
    k[1] *= h/dh
    z = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)[::2, ::2]
    yy, xx = np.mgrid[0:h:2, 0:w:2]
    camera_points = np.stack(((xx+.5-k[0, 2])*z/k[0, 0], (yy+.5-k[1, 2])*z/k[1, 1], z), -1)
    world_from_cv = world_from_first @ np.linalg.inv(relative)
    points = camera_points @ world_from_cv[:3, :3].T + world_from_cv[:3, 3]
    points[~(np.isfinite(z) & (z > 0))] = np.nan
    trimesh.PointCloud(points.reshape(-1, 3).astype(np.float32)).export(dest/"aligned_pcd.ply")
    eye, forward, up = world_from_cv[:3, 3], world_from_cv[:3, 2], -world_from_cv[:3, 1]
    camera = dict(frame=dict(eye=eye.tolist(), lookat=(eye+forward).tolist(), up=up.tolist()),
                  forward=forward.tolist(), K=k.tolist(), width=w, height=h,
                  crop_top=0, crop_left=0, source_size=[h, w])
    write_json(dest/"camera.json", dict(schema="fire3d_single_image_camera_v1", native=camera, reconstruction=camera))


def prepare_multiview(inputs, scene_dir, prediction, world_from_first):
    """Write posed RGB-D in the official ScanNet++ loader's on-disk format."""
    root = scene_dir / "inputs/scannetpp"
    dest = root / "scenes" / inputs.source.scene_id
    (dest / "rgb").mkdir(parents=True, exist_ok=True)
    (dest / "depth").mkdir()
    _, h, w, _ = inputs.rgb.shape
    _, dh, dw = prediction["depth"].shape
    intrinsics = prediction["intrinsics"].astype(np.float64).copy()
    intrinsics[:, 0] *= w / dw
    intrinsics[:, 1] *= h / dh
    poses = world_from_first @ np.linalg.inv(prediction["camera_from_first"])
    for index, rgb in enumerate(inputs.rgb):
        Image.fromarray(rgb).save(dest / "rgb" / f"{index:04d}.png")
        depth = cv2.resize(prediction["depth"][index], (w, h), interpolation=cv2.INTER_LINEAR)
        np.savez_compressed(dest / "depth" / f"{index:04d}.npz", depth=depth,
                            valid=np.isfinite(depth) & (depth > 0))
    write_json(dest / "camera.json", dict(width=w, height=h,
               intrinsics_K=intrinsics.tolist(), poses_c2w=poses.tolist()))
    (root / "whitelist.txt").write_text(inputs.source.scene_id + "\n")
    return root, dest


def prepare_input(inputs, scene_dir):
    rgb = inputs.rgb[0]
    h, w = rgb.shape[:2]
    if h % 32 or w % 32:
        raise ValueError("Fire3D input dimensions must be divisible by 32")
    observation = inputs.depth
    prediction = dict(depth=observation.depth.numpy(), camera_from_first=observation.camera_from_first.numpy(),
                      intrinsics=observation.intrinsics.numpy().copy())
    if observation.metadata.get("intrinsic_pixel_convention") == "integer_indices_from_render_pixel_centres":
        # The shared DTT provider shifts K for integer-index unprojection;
        # FIRE3D's official pixel-centre projection consumes the original K.
        prediction["intrinsics"][:, :2, 2] += 0.5
    # Shared depth providers express every camera relative to the first camera.
    world_from_first = camera_to_world_opencv(inputs.source.frames[0]["camera"], inputs.source.source_subset)
    if len(inputs.source.frames) == 1:
        root = scene_dir / "inputs/single_image"
        dest = root / "data" / inputs.source.scene_id
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(dest / "rgb.jpeg", format="PNG")
        export_prediction(rgb, prediction, dest, world_from_first)
        (root / "single_image_valid.txt").write_text(inputs.source.scene_id + "\n")
    else:
        root, dest = prepare_multiview(inputs, scene_dir, prediction, world_from_first)
    return root
