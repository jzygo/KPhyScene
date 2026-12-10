"""Periodic stage2 visualization in the unchanged Stage1 local frame."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from multi_view_trellisv2_stage1.conditioning import (
    build_grid_evidence,
    object_visual_evidence,
)
from multi_view_trellisv2_stage1.evaluation import save_object_evaluation

from .coarse_geometry import STAGE1_LOCAL_FRAME_CONTRACT
from .model import PartialGeometryStage2, Stage2Condition
from .shape_cache import ShapeLatentCache, get_or_encode_shape_target
from .trellis import (
    Stage2VisualizationComponents,
    decoded_stage2_coords,
    load_visualization_components,
    make_sparse_tensor,
)


def write_mesh_ply(path: str | Path, vertices: Any, faces: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(torch.as_tensor(vertices).detach().cpu(), dtype=np.float32).reshape(-1, 3)
    f = np.asarray(torch.as_tensor(faces).detach().cpu(), dtype=np.int64).reshape(-1, 3)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(v)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"element face {len(f)}\n")
        handle.write("property list uchar int vertex_indices\nend_header\n")
        for point in v:
            handle.write(f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g}\n")
        for face in f:
            handle.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")


class Stage2Evaluator:
    def __init__(
        self,
        model: PartialGeometryStage2,
        cache: ShapeLatentCache,
        *,
        target_encoder: torch.nn.Module,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.cache = cache
        self.target_encoder = target_encoder
        self.device = torch.device(device)
        self.components: Stage2VisualizationComponents | None = None

    def _components(self) -> Stage2VisualizationComponents:
        if self.components is None:
            self.components = load_visualization_components(
                self.model.config, device=self.device
            )
        return self.components

    def _condition(self, obj: Any) -> Stage2Condition:
        grid, visible = build_grid_evidence(
            obj,
            grid_size=int(self.model.config.model.grid_size),
            feature_dim=int(self.model.config.model.dino_feature_dim),
            device=self.device,
        )
        visual_features, visual_cameras = object_visual_evidence(
            obj, device=self.device
        )
        return self.model.prepare_condition(
            grid,
            visible,
            visual_features,
            visual_cameras,
            batch_size=1,
            apply_dropout=False,
        )

    def _cfg_velocity(
        self, sample: Any, time: float, condition: Stage2Condition
    ) -> Any:
        config = self.model.config.model
        timestep = torch.full(
            (sample.shape[0],), float(time) * 1000.0,
            device=sample.device, dtype=torch.float32,
        )
        positive = self.model.forward_denoise(sample, timestep, condition)
        strength = float(config.guidance_strength)
        interval = tuple(getattr(config, "guidance_interval", [0.6, 1.0]))
        if strength == 1.0 or not (float(interval[0]) <= time <= float(interval[1])):
            return positive
        negative = self.model.forward_denoise(
            sample, timestep, condition, unconditional=True
        )
        guided = positive * strength + negative * (1.0 - strength)
        rescale = float(getattr(config, "guidance_rescale", 0.5))
        if rescale > 0:
            sigma = self.model.sigma_min + (1 - self.model.sigma_min) * float(time)
            x0_positive = (1 - self.model.sigma_min) * sample.feats - sigma * positive.feats
            x0_guided = (1 - self.model.sigma_min) * sample.feats - sigma * guided.feats
            # VarLenTensor.std in the official sampler computes the
            # population standard deviation across all sparse tokens and
            # channels of each item.  Evaluation currently samples one item
            # at a time, so correction=0 is the exact dense equivalent.
            std_positive = x0_positive.float().std(correction=0).clamp_min(1.0e-6)
            std_guided = x0_guided.float().std(correction=0).clamp_min(1.0e-6)
            x0_rescaled = x0_guided * (std_positive / std_guided)
            x0 = rescale * x0_rescaled + (1 - rescale) * x0_guided
            guided = guided.replace(((1 - self.model.sigma_min) * sample.feats - x0) / sigma)
        return guided

    @torch.inference_mode()
    def _sample_shape(self, coords: torch.Tensor, condition: Stage2Condition) -> Any:
        features = torch.randn(
            (coords.shape[0], 32), device=self.device, dtype=torch.float32
        )
        sample = make_sparse_tensor(self.model.config, coords, features, batch_size=1)
        steps = int(self.model.config.model.denoise_steps)
        rescale_t = float(getattr(self.model.config.model, "rescale_t", 3.0))
        raw_times = torch.linspace(1.0, 0.0, steps + 1, device=self.device)
        times = rescale_t * raw_times / (1 + (rescale_t - 1) * raw_times)
        for index in range(steps):
            time = float(times[index].item())
            previous = float(times[index + 1].item())
            velocity = self._cfg_velocity(sample, time, condition)
            sample = sample - (time - previous) * velocity
        return sample

    @torch.inference_mode()
    def evaluate_object(
        self,
        sample: Any,
        obj: Any,
        output_dir: str | Path,
        *,
        step: int,
    ) -> dict[str, Any]:
        components = self._components()
        target_record, target_cache_hit = get_or_encode_shape_target(
            self.cache,
            self.target_encoder,
            sample,
            obj,
            self.model.config,
            device=self.device,
        )
        coarse = obj.coarse_geometry
        coarse_occupancy = coarse.object_occupancy(device=self.device)
        inference_coords = decoded_stage2_coords(
            self.model.config,
            components.ss_encoder,
            components.ss_decoder,
            coarse_occupancy,
            max_tokens=int(self.model.config.data.max_shape_tokens),
        )
        condition = self._condition(obj)
        generated = self._sample_shape(inference_coords, condition)
        generated_raw = self.model.denormalize_sparse(generated)
        components.shape_decoder.set_resolution(int(self.model.config.data.shape_resolution))
        generated_meshes = components.shape_decoder(generated_raw)
        generated_mesh = generated_meshes[0]

        target = make_sparse_tensor(
            self.model.config,
            target_record.coords.to(self.device),
            target_record.feats.to(self.device),
            batch_size=1,
        )
        target_mesh = components.shape_decoder(target)[0]
        metadata = save_object_evaluation(
            sample,
            obj,
            generated_mesh.vertices,
            output_dir,
            step=step,
        )
        root = (
            Path(output_dir)
            / str(sample.scene_id)
            / f"object_{int(obj.mask_id):05d}"
        )
        write_mesh_ply(
            root / "generated_shape_local.ply",
            generated_mesh.vertices,
            generated_mesh.faces,
        )
        write_mesh_ply(
            root / "target_shape_decoded_local.ply",
            target_mesh.vertices,
            target_mesh.faces,
        )
        metadata.update({
            "stage": "TRELLIS.2 shape SLat stage2",
            "shape_resolution": int(self.model.config.data.shape_resolution),
            "flow_resolution": int(self.model.config.data.flow_resolution),
            "target_coord_source": "online official shape encoder target (teacher support)",
            "inference_coord_source": "partial-normalized triangles -> unchanged stage1 occupancy -> SS encode/decode -> flow support",
            "target_frame_contract": STAGE1_LOCAL_FRAME_CONTRACT,
            "coarse_aabb_frame": coarse.frame.to_dict(),
            "dtt_predicted_center_da3_first": None
            if getattr(obj, "dtt_predicted_center_da3", None) is None
            else torch.as_tensor(obj.dtt_predicted_center_da3).tolist(),
            "object_frame_center_da3_first": None
            if getattr(obj, "object_center_da3", None) is None
            else torch.as_tensor(obj.object_center_da3).tolist(),
            "stage1_voxel_resolution": coarse.source_resolution,
            "stage1_occupied_voxels": int(len(coarse.source_coords)),
            "stage1_object_occupied_voxels": int(coarse_occupancy.sum().item()),
            "initial_feature_source": "Gaussian N(0,I), 32 channels per inference coordinate",
            "target_shape_tokens": int(target_record.tokens),
            "target_cache_hit": bool(target_cache_hit),
            "inference_shape_tokens": int(inference_coords.shape[0]),
            "shape_cache_key": target_record.key,
            "generated_mesh_vertices": int(len(generated_mesh.vertices)),
            "generated_mesh_faces": int(len(generated_mesh.faces)),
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
        objects = sample.objects[: max_objects or len(sample.objects)]
        records = []
        try:
            for index, obj in enumerate(objects, start=1):
                started = time.perf_counter()
                print(
                    f"[stage2 eval] step={step} scene={sample.scene_id} "
                    f"object={index}/{len(objects)} mask_id={obj.mask_id} starting",
                    flush=True,
                )
                records.append(self.evaluate_object(sample, obj, output_dir, step=step))
                print(
                    f"[stage2 eval] step={step} object={index}/{len(objects)} "
                    f"finished in {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        finally:
            self.model.train(was_training)
        return records


__all__ = ["Stage2Evaluator", "write_mesh_ply"]
