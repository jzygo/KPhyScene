"""Ours stage1 inference."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from contextlib import nullcontext
import copy
from pipeline.config import PipelineConfig
from pipeline.runtime.timing import _InferenceTimer
from pipeline.runtime.io import _json_dump, _safe_name
from .model_utils import _chunks, _autocast, _release_cuda, _load_checkpoint_into, _batched_grid_evidence, _batched_visual_evidence, _decoded_points_by_batch, _checkpoint_initialization

def _run_stage1(
    config: PipelineConfig,
    stage1_config: Any,
    sample: Any,
    scene_dir: Path,
    device: Any,
    stage2_config: Any,
    inference_timer: _InferenceTimer | None = None,
    *, model_cache=None,
) -> tuple[list[Any], dict[str, Any]]:
    import torch
    from multi_view_trellisv2_stage1.model import PartialGeometryStage1
    from multi_view_trellisv2_stage1.trellis import (
        compose_source,
        euler_sample,
        points_to_occupancy,
        inference_condition_cache,
    )
    from multi_view_trellisv2_stage2.trellis import decoded_stage2_coords
    from pipeline.artifacts.coordinates import (
        CoarseObjectFrame,
        affine_object_to_world,
    )

    # The fine-tuned checkpoint restores every trainable flow tensor. Load
    # only the frozen encoder/decoder from the official component weights.
    def load_model():
        with _checkpoint_initialization():
            model = PartialGeometryStage1.from_config(
                stage1_config, device=device, load_flow_weights=False
            )
        checkpoint = _load_checkpoint_into(model, config.paths.stage1_checkpoint)
        if model_cache is not None and getattr(model_cache, "fused_norm", False):
            from .inference_kernels import install_flow_kernels
            model_cache.accelerations.update(install_flow_kernels(model.flow))
        return model.eval(), checkpoint
    model, checkpoint = (model_cache.get("stage1:" + str(config.paths.stage1_checkpoint), load_model)
                         if model_cache is not None else load_model())
    completed: list[Any] = []
    for object_batch in _chunks(sample.objects, config.inference.instance_batch_size):
        partial_occupancy = torch.cat(
            [
                points_to_occupancy(
                    torch.as_tensor(obj.partial_local, device=device),
                    resolution=int(stage1_config.data.voxel_resolution),
                )
                for obj in object_batch
            ],
            dim=0,
        )
        grids, grid_visible = _batched_grid_evidence(model, object_batch, device)
        visual, cameras = _batched_visual_evidence(object_batch, device)
        timer_context = (
            inference_timer.measure("stage1")
            if inference_timer is not None
            else nullcontext()
        )
        with timer_context, torch.inference_mode(), _autocast(
            device, stage1_config.train.precision
        ):
            partial_latent = model.encode(partial_occupancy)
            from multi_view_trellisv2_stage1.conditioning import geometry_state_masks

            known_free = torch.cat([
                torch.as_tensor(obj.known_free, device=device) if obj.known_free is not None
                else torch.zeros_like(partial_occupancy[:1], dtype=torch.bool)
                for obj in object_batch
            ])
            support, free, confidence = geometry_state_masks(
                partial_occupancy, known_free, latent_resolution=int(partial_latent.shape[-1]))
            support, free, confidence = (value.to(partial_latent) for value in (support, free, confidence))
            initial = compose_source(
                partial_latent,
                confidence,
                rho=float(stage1_config.model.source_partial_weight),
            )
            aggregate = model.aggregate_grid(grids, grid_visible)
            grid = aggregate.features
            spatial, spatial_mask = model.spatial_condition(
                grid, grid_visible=aggregate.visible, support=support, known_free=free
            )
            visual_condition, visual_mask = model.visual_condition(
                visual, cameras, batch_size=len(object_batch)
            )
            visual_bias = model.visual_attention_bias(
                visual, cameras, batch_size=len(object_batch)
            )
            from multi_view_trellisv2_stage1.model import _combine_conditions

            condition, _, attention_bias = _combine_conditions(
                spatial, spatial_mask, visual_condition, visual_mask, visual_bias
            )
            with inference_condition_cache(model.flow):
                generated_latent = euler_sample(
                    model.flow,
                    initial,
                    condition,
                    steps=int(config.inference.stage1_steps),
                    sigma_min=float(stage1_config.model.flow_sigma_min),
                    model_kwargs={"attention_bias": attention_bias,
                                  "spatial_token_counts": spatial_mask.sum(dim=1)},
                )
            decoded = model.decode(generated_latent)
        generated_records = _decoded_points_by_batch(decoded)
        for batch_index, (obj, generated_stage1) in enumerate(
            zip(object_batch, generated_records)
        ):
            if len(generated_stage1) == 0:
                continue
            frame = CoarseObjectFrame.from_stage1(
                predicted_center_da3=obj.predicted_center_da3,
                partial_scale_da3=obj.partial_scale,
                voxel_size=1.0 / float(decoded.shape[-1]),
            )
            object_space_coarse = generated_stage1.cpu()
            reframed = copy.copy(obj)
            # Stage2/3 retain stage1 geometry and spatial conditions unchanged.
            reframed.full_local = object_space_coarse
            reframed.object_center_da3 = torch.tensor(frame.center_da3)
            reframed.object_space_scale = float(frame.da3_to_object_scale)
            reframed.coarse_frame = frame
            reframed.generated_stage1_local = generated_stage1
            reframed.generated_coarse_object_space = object_space_coarse
            inverse_view = int(obj.world_inverse_view_position)
            reframed.object_to_world = affine_object_to_world(
                frame,
                world_from_first=sample.world_from_first,
                rho=float(obj.rho_s),
                gt_camera_from_first=sample.metadata.get("gt_camera_from_first"),
                gt_intrinsics=sample.metadata.get("gt_intrinsics"),
                da3_camera_from_first=sample.metadata.get("da3_camera_from_first"),
                da3_intrinsics=sample.metadata.get("da3_intrinsics"),
                view_index=inverse_view,
                geometry_rebase=sample.metadata.get("geometry_rebase"),
            )
            reframed.world_inverse_view_position = inverse_view
            source_volume = decoded[batch_index : batch_index + 1]
            source_threshold = (
                0.5
                if float(source_volume.min()) >= 0.0
                and float(source_volume.max()) <= 1.0
                else 0.0
            )
            source_occupancy = (source_volume >= source_threshold).float()
            timer_context = (
                inference_timer.measure("stage1_to_stage2_coords")
                if inference_timer is not None
                else nullcontext()
            )
            with timer_context, torch.inference_mode(), _autocast(
                device, stage1_config.train.precision
            ):
                coords4 = decoded_stage2_coords(
                    stage2_config,
                    model.encoder,
                    model.decoder,
                    source_occupancy,
                    max_tokens=int(stage2_config.data.max_shape_tokens),
                )
            reframed.stage2_coords = coords4[:, 1:].detach().cpu().to(torch.int32)
            root = scene_dir / "objects" / f"object_{int(obj.mask_id):05d}_{_safe_name(obj.object_id)}"
            root.mkdir(parents=True, exist_ok=True)
            reframed.output_dir = root
            _json_dump(
                root / "transform.json",
                {
                    "mask_id": int(obj.mask_id),
                    "object_id": str(obj.object_id),
                    "category": obj.category,
                    "predicted_center_da3": torch.as_tensor(obj.predicted_center_da3).tolist(),
                    "stage1_partial_scale_da3": float(torch.as_tensor(obj.partial_scale)),
                    "coarse_aabb_frame": frame.to_dict(),
                    "object_to_world": reframed.object_to_world.tolist(),
                    "geometry_rebase": obj.geometry_rebase,
                    "depth_source": config.inference.depth_source,
                    "world_inverse_selected_view_position": inverse_view,
                    "world_inverse_view_index": int(sample.view_indices[inverse_view]),
                    "stage1_to_stage2_handoff": "stage1_local_identity",
                    "stage1_source_occupied_voxels": int(source_occupancy.sum().item()),
                    "stage1_object_occupied_voxels": int(source_occupancy.sum().item()),
                    "stage2_support_tokens": int(len(reframed.stage2_coords)),
                    "coordinate_chain": (
                        "stage1 local occupied voxel cells -> SS encoder/decoder "
                        "and support pooling -> stage2/stage3 in stage1 local space "
                        "-> generation first-camera coordinates -> world; "
                        "see geometry_rebase and object_to_world"
                    ),
                },
            )
            completed.append(reframed)
        del partial_occupancy, grids, grid_visible, visual, cameras, decoded
    if not completed:
        raise RuntimeError("stage1 generated no non-empty coarse object geometry")
    del model
    if model_cache is None or not model_cache.resident:
        _release_cuda()
    return completed, checkpoint
