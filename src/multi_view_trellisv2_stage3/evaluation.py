"""Teacher-shape texture sampling, decoded-PBR metrics and canonical views."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from multi_view_trellisv2_stage1.evaluation import save_object_evaluation
from multi_view_trellisv2_stage1.conditioning import object_visual_evidence
from multi_view_trellisv2_stage2.evaluation import write_mesh_ply

from .model import PartialGeometryStage3, Stage3Condition
from .targets import TargetCaches, TextureLatentRecord, get_or_encode_texture_target
from .trellis import Stage3VisualizationComponents, load_visualization_components, make_sparse_tensor


def _write_pbr_ply(path: Path, voxel: Any, *, resolution: int, limit: int = 200000) -> None:
    coords = voxel.coords[:, 1:].detach().cpu().numpy().astype(np.float32)
    attrs = voxel.feats.detach().float().cpu().clamp(0, 1).numpy()
    if len(coords) > limit:
        keep = np.linspace(0, len(coords) - 1, limit).round().astype(np.int64)
        coords, attrs = coords[keep], attrs[keep]
    points = (coords + 0.5) / float(resolution) - 0.5
    rgb = np.clip(attrs[:, :3] * 255, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("property float metallic\nproperty float roughness\nproperty float alpha\nend_header\n")
        for point, color, attr in zip(points, rgb, attrs):
            handle.write(
                f"{point[0]:.7g} {point[1]:.7g} {point[2]:.7g} "
                f"{color[0]} {color[1]} {color[2]} {attr[3]:.6g} "
                f"{attr[4]:.6g} {attr[5]:.6g}\n"
            )


def _canonical_projection(
    coords: np.ndarray,
    attrs: np.ndarray,
    *,
    axis: int,
    sign: int,
    field: slice,
    resolution: int,
    size: int = 256,
) -> np.ndarray:
    uv_axes = [value for value in range(3) if value != axis]
    px = np.clip(coords[:, uv_axes[0]] * size // resolution, 0, size - 1)
    py = np.clip((resolution - 1 - coords[:, uv_axes[1]]) * size // resolution, 0, size - 1)
    flat = py * size + px
    order = np.lexsort((sign * coords[:, axis], flat))
    sorted_flat = flat[order]
    take = order[np.r_[sorted_flat[1:] != sorted_flat[:-1], True]]
    value = attrs[take, field]
    if value.shape[1] == 1:
        value = np.repeat(value, 3, axis=1)
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    canvas[py[take], px[take]] = np.clip(value[:, :3] * 255, 0, 255).astype(np.uint8)
    return canvas


def _save_projection_sheet(path: Path, generated: Any, target: Any, *, resolution: int) -> None:
    from PIL import Image, ImageDraw

    fields = (("base color", slice(0, 3)), ("metallic", slice(3, 4)),
              ("roughness", slice(4, 5)), ("alpha", slice(5, 6)))
    views = ((0, 1, "+X"), (1, 1, "+Y"), (2, 1, "+Z"))
    size, label = 192, 20
    panels: list[np.ndarray] = []
    for name, field in fields:
        row = []
        for voxel in (target, generated):
            coords = voxel.coords[:, 1:].detach().cpu().numpy().astype(np.int64)
            attrs = voxel.feats.detach().float().cpu().clamp(0, 1).numpy()
            row.extend(
                _canonical_projection(
                    coords, attrs, axis=axis, sign=sign, field=field,
                    resolution=resolution, size=size,
                )
                for axis, sign, _ in views
            )
        panels.append(np.concatenate(row, axis=1))
    sheet = np.concatenate(panels, axis=0)
    image = Image.new("RGB", (sheet.shape[1], sheet.shape[0] + label), (24, 24, 24))
    image.paste(Image.fromarray(sheet), (0, label))
    draw = ImageDraw.Draw(image)
    draw.text((4, 3), "target: +X +Y +Z                         generated: +X +Y +Z", fill="white")
    for row, (name, _) in enumerate(fields):
        draw.text((4, label + row * size + 3), name, fill=(255, 220, 60))
    image.save(path)


def _matched_decoded_features(generated: Any, target: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
    if torch.equal(generated.coords, target.coords):
        return generated.feats.float(), target.feats.float(), int(len(target.coords))
    generated_lookup = {
        tuple(map(int, coord)): index
        for index, coord in enumerate(generated.coords.detach().cpu().tolist())
    }
    target_lookup = {
        tuple(map(int, coord)): index
        for index, coord in enumerate(target.coords.detach().cpu().tolist())
    }
    shared = sorted(set(generated_lookup).intersection(target_lookup))
    if not shared:
        raise ValueError("generated and target PBR decodes have no shared coordinates")
    gi = torch.tensor([generated_lookup[key] for key in shared], device=generated.device)
    ti = torch.tensor([target_lookup[key] for key in shared], device=target.device)
    return generated.feats[gi].float(), target.feats[ti].float(), len(shared)


class Stage3Evaluator:
    def __init__(
        self,
        model: PartialGeometryStage3,
        caches: TargetCaches,
        *,
        shape_encoder: torch.nn.Module,
        texture_encoder: torch.nn.Module,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.caches = caches
        self.shape_encoder = shape_encoder
        self.texture_encoder = texture_encoder
        self.device = torch.device(device)
        self.components: Stage3VisualizationComponents | None = None

    def _components(self) -> Stage3VisualizationComponents:
        if self.components is None:
            self.components = load_visualization_components(
                self.model.config, device=self.device
            )
        return self.components

    def _condition(self, obj: Any) -> Stage3Condition:
        visual, cameras = object_visual_evidence(obj, device=self.device)
        return self.model.prepare_condition(
            visual, cameras, batch_size=1, apply_dropout=False
        )

    def _velocity(self, latent: Any, time: float, condition: Stage3Condition, shape: Any) -> Any:
        timestep = torch.full(
            (latent.shape[0],), time * 1000.0, device=self.device, dtype=torch.float32
        )
        positive = self.model.forward_denoise(latent, timestep, condition, shape)
        strength = float(self.model.config.model.guidance_strength)
        interval = self.model.config.model.guidance_interval
        if strength == 1.0 or not (float(interval[0]) <= time <= float(interval[1])):
            return positive
        negative = self.model.forward_denoise(
            latent, timestep, condition, shape, unconditional=True
        )
        guided = positive * strength + negative * (1.0 - strength)
        rescale = float(self.model.config.model.guidance_rescale)
        if rescale > 0:
            sigma = self.model.sigma_min + (1 - self.model.sigma_min) * time
            x0_positive = (1 - self.model.sigma_min) * latent.feats - sigma * positive.feats
            x0_guided = (1 - self.model.sigma_min) * latent.feats - sigma * guided.feats
            ratio = x0_positive.float().std(correction=0) / x0_guided.float().std(correction=0).clamp_min(1.0e-6)
            x0 = rescale * x0_guided * ratio + (1 - rescale) * x0_guided
            guided = guided.replace(((1 - self.model.sigma_min) * latent.feats - x0) / sigma)
        return guided

    @torch.inference_mode()
    def _sample(self, shape: Any, condition: Stage3Condition) -> Any:
        latent = shape.replace(torch.randn_like(shape.feats))
        steps = int(self.model.config.model.denoise_steps)
        rescale = float(self.model.config.model.rescale_t)
        raw = torch.linspace(1.0, 0.0, steps + 1, device=self.device)
        times = rescale * raw / (1 + (rescale - 1) * raw)
        for index in range(steps):
            current = float(times[index])
            previous = float(times[index + 1])
            latent = latent - (current - previous) * self._velocity(
                latent, current, condition, shape
            )
        return latent

    @torch.inference_mode()
    def evaluate_object(self, sample: Any, obj: Any, output_dir: str | Path, *, step: int) -> dict[str, Any]:
        target_record, texture_hit, shape_hit = get_or_encode_texture_target(
            self.caches,
            self.shape_encoder,
            self.texture_encoder,
            sample,
            obj,
            self.model.config,
            device=self.device,
        )
        shape_raw = make_sparse_tensor(
            self.model.config, target_record.coords.to(self.device),
            target_record.shape_feats.to(device=self.device, dtype=torch.float32), batch_size=1,
        )
        shape = shape_raw.replace(self.model.normalize_feats(shape_raw.feats))
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
            str(self.model.config.train.precision).lower()
        )
        flow_autocast = (torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)
                         if self.device.type == "cuda" else nullcontext())
        with flow_autocast:
            condition = self._condition(obj)
            generated_normalized = self._sample(shape, condition)
        generated_raw = self.model.denormalize_texture_sparse(generated_normalized)
        generated_raw = generated_raw.replace(generated_raw.feats.float())
        target_raw = make_sparse_tensor(
            self.model.config, target_record.coords.to(self.device),
            target_record.texture_feats.to(device=self.device, dtype=torch.float32), batch_size=1,
        )

        components = self._components()
        components.shape_decoder.set_resolution(int(self.model.config.data.shape_resolution))
        # Sparse VAE convolutions retain their loader-selected internal dtype;
        # inheriting flow BF16 autocast makes spconv algorithm selection fail.
        vae_autocast = (torch.autocast("cuda", enabled=False)
                        if self.device.type == "cuda" else nullcontext())
        with vae_autocast:
            meshes, subdivisions = components.shape_decoder(shape_raw, return_subs=True)
            generated_voxel = components.texture_decoder(
                generated_raw, guide_subs=subdivisions
            ) * 0.5 + 0.5
            target_voxel = components.texture_decoder(
                target_raw, guide_subs=subdivisions
            ) * 0.5 + 0.5
        generated_feats, target_feats, matched = _matched_decoded_features(
            generated_voxel, target_voxel
        )
        mae = (generated_feats - target_feats).abs().mean(dim=0)
        latent_target = self.model.normalize_texture(target_raw.feats)
        latent_mse = torch.mean((generated_normalized.feats.float() - latent_target.float()) ** 2)

        metadata = save_object_evaluation(
            sample, obj, meshes[0].vertices, output_dir, step=step
        )
        root = Path(output_dir) / str(sample.scene_id) / f"object_{int(obj.mask_id):05d}"
        resolution = int(self.model.config.data.shape_resolution)
        write_mesh_ply(root / "teacher_shape_local.ply", meshes[0].vertices, meshes[0].faces)
        _write_pbr_ply(root / "generated_pbr_voxel_preview_local.ply", generated_voxel, resolution=resolution)
        _write_pbr_ply(root / "target_pbr_voxel_preview_local.ply", target_voxel, resolution=resolution)
        _save_projection_sheet(root / "pbr_canonical_views.png", generated_voxel, target_voxel, resolution=resolution)
        metadata.update({
            "stage": "TRELLIS.2 shape-conditioned texture SLat stage3",
            "shape_source": "online official shape encoder target (teacher condition)",
            "texture_source": "local textured GLB -> official PBR voxelizer -> texture encoder",
            "shape_texture_coordinate_contract": "exact shared sparse coordinates",
            "target_cache_key": target_record.key,
            "shape_cache_key": target_record.metadata.get("shape_cache_key"),
            "texture_cache_hit": bool(texture_hit),
            "shape_cache_hit": bool(shape_hit),
            "latent_tokens": int(target_record.tokens),
            "decoded_matched_tokens": int(matched),
            "pbr_voxel_preview_max_points": 200000,
            "normalized_texture_latent_mse": float(latent_mse),
            "decoded_pbr_mae": {
                "base_color": float(mae[:3].mean()),
                "metallic": float(mae[3]),
                "roughness": float(mae[4]),
                "alpha": float(mae[5]),
            },
        })
        (root / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return metadata

    @torch.inference_mode()
    def evaluate_scene(
        self,
        sample: Any,
        output_dir: str | Path,
        *,
        step: int,
        max_objects: int | None = None,
    ) -> list[dict[str, Any]]:
        was_training = self.model.training
        self.model.eval()
        records = [
            self.evaluate_object(sample, obj, output_dir, step=step)
            for obj in sample.objects[: max_objects or len(sample.objects)]
        ]
        self.model.train(was_training)
        return records


__all__ = ["Stage3Evaluator"]
