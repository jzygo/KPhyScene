"""Run 3D-Fixer's official single-object inference in its own interpreter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import trimesh
from PIL import Image

CROP_SIZE = 518


def load_pipeline(settings):
    from threeDFixer.pipelines import ThreeDFixerPipeline
    from pipeline.runtime.native import install_local_dinov2

    install_local_dinov2(ThreeDFixerPipeline, settings["dino_source"], settings["dino_checkpoint"])
    pipeline = ThreeDFixerPipeline.from_pretrained(settings["model_dir"], compile=settings["compile"])
    pipeline.cuda()
    return pipeline


def camera_parameters(observations, image_size):
    """Official rays use pixel centres; SLAT projection uses normalized K."""
    width, height = image_size
    k = torch.from_numpy(observations["intrinsics"].copy()).float()
    k[:2, 2] += 0.5  # shared integer-index K → official x+.5/y+.5 rays
    normalized_k = k.clone()
    normalized_k[0] /= width
    normalized_k[1] /= height
    c2w_cv = torch.from_numpy(observations["camera_to_world"].copy()).float()
    c2w_gl = c2w_cv.clone()
    c2w_gl[:3, 1:3] *= -1
    return k, normalized_k, c2w_gl, c2w_cv


def export_mesh(outputs, transforms, path, material, texture_size, decimation_target):
    from threeDFixer.datasets.utils import transform_vertices

    coarse_trans, coarse_scale, fine_trans, fine_scale = transforms

    def to_world(vertices):
        return transform_vertices(
            vertices, ops=["scale", "translation", "scale", "translation"],
            params=[fine_scale, fine_trans[None], coarse_scale, coarse_trans[None]])

    if material:
        from threeDFixer.utils.postprocessing_utils import to_glb

        # Simplify before UV parametrization and baking: decimating the final
        # textured GLB would discard its UVs. The official API takes a fraction
        # of faces to remove, rather than an absolute face budget.
        face_count = len(outputs["mesh"][0].faces)
        reduction = max(0.0, 1.0 - decimation_target / max(1, face_count))
        with torch.enable_grad():
            mesh = to_glb(outputs["gaussian"][0], outputs["mesh"][0], simplify=reduction,
                          texture_size=texture_size, transform_fn=to_world)
    else:
        decoded = outputs["mesh"][0]
        mesh = trimesh.Trimesh(vertices=to_world(decoded.vertices.cpu().numpy()),
                               faces=decoded.faces.cpu().numpy(), process=False)
    mesh.export(path)


@torch.no_grad()
def run(job):
    settings = job["settings"]
    sys.path.insert(0, settings["root"])
    import cv2
    from threeDFixer.datasets.utils import (
        edge_mask_morph_gradient, process_scene_image, process_instance_image,
    )

    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pipeline = load_pipeline(settings)
    input_dir, native_dir = Path(job["input_dir"]), Path(job["native_dir"])
    native_dir.mkdir(parents=True)
    image = Image.open(input_dir / "rgb.png").convert("RGB")
    observations = np.load(input_dir / "observations.npz")
    depth = torch.from_numpy(observations["depth"]).float()
    depth_mask = np.isfinite(observations["depth"]) & (observations["depth"] > 0)
    k, normalized_k, c2w_gl, c2w_cv = camera_parameters(observations, image.size)
    labels = observations["instances"]
    objects = sorted(job["objects"], key=lambda item: int(np.count_nonzero(labels == item["mask_id"])))
    selected = objects[-job["max_objects"]:]
    omitted = [item["mask_id"] for item in objects[:-job["max_objects"]]]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    records, skipped = [], []
    for item in selected:
        mask_id = item["mask_id"]
        # Depth holes must not change the image alpha or become object edges.
        instance_mask = (labels == mask_id).astype(np.uint8)
        valid_instance = (instance_mask > 0) & depth_mask
        valid_ratio = float(valid_instance.mean())
        edge = edge_mask_morph_gradient(instance_mask, kernel, 2)
        color_mask = (instance_mask > edge).astype(np.float32) + edge.astype(np.float32) * 0.5
        if valid_ratio < settings["valid_ratio_threshold"]:
            reason = "insufficient_valid_depth"
        elif not np.any(valid_instance & (color_mask > 0.8)):
            reason = "no_foreground_depth"
        else:
            reason = None
        if reason:
            skipped.append(dict(mask_id=mask_id, reason=reason, valid_ratio=valid_ratio))
            print(f"3D-Fixer skipped mask {mask_id}: {reason}", flush=True)
            continue
        _, scene_image = process_scene_image(image, instance_mask, CROP_SIZE)
        instance_image, alpha, rays_o, rays_d, points_mask, rays_t = process_instance_image(
            image, instance_mask, color_mask, depth, k, c2w_gl, CROP_SIZE)
        valid = torch.isfinite(rays_t) & (rays_t > 0)
        points = (rays_o[valid] + rays_d[valid] * rays_t[valid, None]).numpy()
        points_mask = points_mask[valid.numpy()]
        outputs, *transforms = pipeline.run(
            torch.cat([instance_image, alpha]).cuda(), scene_image_masked=scene_image.cuda(),
            seed=seed, extrinsics=c2w_cv.cuda(), intrinsics=normalized_k.cuda(),
            points=points, points_mask=points_mask,
            sparse_structure_sampler_params=settings["sparse_structure_sampler_params"],
            slat_sampler_params=settings["slat_sampler_params"],
            formats=["mesh", "gaussian"] if job["material"] else ["mesh"])
        path = native_dir / f"object_{mask_id}.glb"
        export_mesh(outputs, transforms, path, job["material"], job["texture_size"],
                    job["decimation_target"])
        coarse_trans, coarse_scale, fine_trans, fine_scale = transforms
        records.append(dict(**item, glb=str(path), valid_ratio=valid_ratio,
                            coarse_trans=np.asarray(coarse_trans).tolist(), coarse_scale=float(coarse_scale),
                            fine_trans=np.asarray(fine_trans).tolist(), fine_scale=float(fine_scale)))
        print(f"3D-Fixer generated mask {mask_id}: {path}", flush=True)
        del outputs, instance_image, alpha, scene_image
        torch.cuda.empty_cache()
    result = dict(objects=records, inference=dict(
        entrypoint="ThreeDFixerPipeline.run", conditioning_crop_size=CROP_SIZE,
        edge_kernel_size=7, edge_iterations=2, intrinsics="normalized_pixel_centres",
        instance_selection="top_area", omitted_mask_ids=omitted,
        skipped_mask_ids=[item["mask_id"] for item in skipped], skipped_objects=skipped,
        material_decoded=job["material"]))
    (native_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.job.read_text()))


if __name__ == "__main__":
    main()
