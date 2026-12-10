"""DTT centres and the geometry/visual evidence consumed by ours."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from contextlib import nullcontext
import json
import numpy as np
from pipeline.config import PipelineConfig
from pipeline.runtime.timing import _InferenceTimer
from types import SimpleNamespace
from pipeline.contracts import SceneTask
from pipeline.runtime.timing import _TimedInferenceModel
from multi_view_trellisv2_common.depth_geometry import filter_partial_cloud_contradictions
from multi_view_trellisv2_common.geometry_contract import geometry_view_index
from multi_view_trellisv2_common.scene_index import SceneEntry, SceneIndex
from multi_view_trellisv2_common.raster_geometry import resize_intrinsics
from .model_utils import _chunks, _autocast, _release_cuda, _load_checkpoint, _stage1_config

def _sample_scene_observations(dataset: Any, task: SceneTask, source, *, frame_source=None):
    """DTT consumes the dataset adapter's exact views without resampling."""
    indices = list(source.view_indices)
    sample = dataset.sample(
        int(task.seed), scene_id=task.scene_id, view_indices=indices,
        view_count=len(indices), sample_rank=0, build_targets=False,
        apply_boundary_filter=False, _resample_attempt=64,
        **({"frame_source": frame_source} if frame_source is not None else {}),
    )
    if tuple(sample.view_indices) != tuple(indices):
        raise RuntimeError("DTT changed the explicitly selected region views")
    return sample, source.selection


def _prepare_scene_observations(
    config: PipelineConfig,
    task: SceneTask,
    scene_dir: Path,
    device: Any,
    inference_timer: _InferenceTimer | None = None,
    inputs=None,
    *, model_cache=None, frame_source=None,
):
    """Run DTT observation construction and build stage1 inference objects."""

    import torch
    from depth_to_translation.data import DepthTranslationDataset
    from depth_to_translation.config import DepthToTranslationConfig
    from depth_to_translation.model import ObjectTranslationTransformer
    from multi_view_trellisv2_stage1.center_predictor import V2CenterPredictor
    from multi_view_trellisv2_stage1.conditioning import (
        crop_object_views, image_geometry_states, depth_known_free,
    )
    from multi_view_trellisv2_stage1.dataset import (
        PreparedObject,
        Stage1SceneSample,
        _feature_layout,
        _frame_lookup,
        _load_scene,
    )
    from multi_view_trellisv2_stage1.geometry import (
        normalize_partial_by_predicted_center,
    )
    from multi_view_trellisv2_common.gt_geometry import GEOMETRY_CONTRACT
    from multi_view_trellisv2_common.coordinate_adapter import (
        compile_first_camera_targets,
    )

    if inputs is None:
        from pipeline.datasets.scene import prepare_source, prepare_inputs
        from pipeline.methods import requirements
        source = prepare_source(config, task, scene_dir)
        inputs = prepare_inputs(source, requirements("ours"), config, task, device, inference_timer)
    source = inputs.source
    use_gt = config.inference.depth_source == "gt"
    stage1_config = (model_cache.get("stage1_config:" + str(config.paths.stage1_checkpoint), lambda: _stage1_config(config))
                     if model_cache is not None else _stage1_config(config))
    # Keep only checkpoint configuration here; predictor construction uses the
    # same finalized inference configuration as the uncached path below.
    if model_cache is not None:
        saved_dtt = model_cache.get("dtt_config:" + str(config.paths.dtt_checkpoint),
            lambda: dict(_load_checkpoint(config.paths.dtt_checkpoint).get("config", {})))
        dtt_payload = {"config": saved_dtt}
    else:
        dtt_payload = _load_checkpoint(config.paths.dtt_checkpoint)
    dtt_config = DepthToTranslationConfig(**{
        key: value for key, value in dtt_payload.get("config", {}).items()
        if key in DepthToTranslationConfig.__dataclass_fields__
    })
    dtt_config.gradient_checkpointing = False
    dtt_config.store_anchor_view_features = True
    dtt_config.disable_scale_supervision = True
    dtt_config.view_buckets = tuple(config.inference.view_buckets)
    dtt_config.seed = int(config.inference.seed)
    dtt_config.dataset_root = str(source.root.parent.resolve())
    dtt_config.output_dir = str(scene_dir / "observation_cache")
    if frame_source is None:
        from pipeline.datasets.scene import write_scene_index
        dtt_config.index_path = write_scene_index(source, scene_dir / "input_scene_index.json")
        entries = tuple(SceneEntry(**row) for row in json.loads(
            Path(dtt_config.index_path).read_text()
        )["scenes"])
    else:
        entries = (SceneEntry(source.scene_id, source.subset, str(source.root), 0, 0, len(source.frames)),)
    dtt_config.subsets = (source.subset,)
    dtt_config.min_views = len(source.scene["frames"])
    dtt_config.da3_checkpoint = config.depth.da3_checkpoint
    dtt_config.dinov3_checkpoint = config.paths.dino_checkpoint
    dtt_config.vecsetx_checkpoint = config.paths.vecsetx_checkpoint
    if source.subset == "3DFRONT":
        dtt_config.view_buckets = (1,)
    # DTT prepends the merged background record before applying its candidate
    # cap. Keep a small foreground reserve here; the requested max is applied
    # below after semantic/background and geometric filtering.
    dtt_config.max_objects = min(
        512, max(16, int(config.inference.max_objects) + 1)
    )
    dtt_config.dino_batch_size = int(config.inference.dino_crop_batch_size)
    dtt_config.__post_init__()
    dataset = DepthTranslationDataset(
        dtt_config, device=device, require_depth=True,
        da3=None, geometry_provider=inputs.depth,
        scene_index=SceneIndex(str(source.root.parent), entries),
    )
    dataset._scene_cache[source.scene_id] = source.scene
    if model_cache is not None:
        from depth_to_translation.vecsetx import LocalVecSetXEncoder
        from depth_to_translation.vision import FrozenDINOv3Encoder
        dataset.vecsetx = model_cache.get("vecsetx:" + str(dtt_config.vecsetx_checkpoint),
            lambda: LocalVecSetXEncoder(dtt_config.vecsetx_checkpoint, device,
                point_count=dtt_config.vecsetx_point_count, parameter_dtype=dtt_config.frozen_precision))
        dataset.codvae = dataset.vecsetx
        dataset.dino = model_cache.get("dino:" + str(dtt_config.dinov3_checkpoint),
            lambda: FrozenDINOv3Encoder(dtt_config.dinov3_checkpoint, device,
                parameter_dtype=dtt_config.frozen_precision))
    if inference_timer is not None:
        # ``DepthTranslationDataset.sample`` combines source I/O and model
        # calls.  Load its models before sampling, then proxy only the model
        # methods so image/manifest reads and geometric bookkeeping stay out
        # of the inference total.
        dataset._ensure_models()
        dataset.vecsetx = _TimedInferenceModel(
            dataset.vecsetx, inference_timer, "vecsetx"
        )
        dataset.codvae = dataset.vecsetx
        dataset.dino = _TimedInferenceModel(
            dataset.dino, inference_timer, "dino"
        )
    dtt_sample, view_selection = _sample_scene_observations(dataset, task, source, frame_source=frame_source)
    if dtt_sample.scene_id != task.scene_id:
        raise RuntimeError(
            f"explicit scene {task.scene_id} unexpectedly resampled as {dtt_sample.scene_id}"
        )
    scene = _load_scene(dataset, dtt_sample.scene_id)
    frames = _frame_lookup(scene, dtt_sample.view_indices)
    first_from_world, _, gt_camera_from_first = compile_first_camera_targets(
        frames, source.source_subset
    )
    world_from_first = np.linalg.inv(first_from_world)
    depth = dtt_sample.metadata.get("da3_depth")
    if depth is None:
        raise RuntimeError("DTT observation sample did not retain DA3 depth")
    dtt_rho = rho = 1.0
    if use_gt:
        rho_source = "clean GT first-camera coordinates"
    elif inputs.depth.metadata.get("depth_calibration") is None:
        rho_source = "uncalibrated DA3 in supplied first-camera coordinates"
    else:
        rho_source = "globally calibrated DA3 in clean GT first-camera coordinates"

    def load_predictor():
        payload = _load_checkpoint(config.paths.dtt_checkpoint) if model_cache is not None else dtt_payload
        center_model = ObjectTranslationTransformer.from_config(dtt_config)
        center_model.load_state_dict(payload["model"], strict=True)
        return V2CenterPredictor(center_model.to(device).eval(), device)
    predictor = (model_cache.get("dtt:" + str(config.paths.dtt_checkpoint), load_predictor)
                 if model_cache is not None else load_predictor())
    del dtt_payload
    timer_context = (
        inference_timer.measure("center_predictor")
        if inference_timer is not None
        else nullcontext()
    )
    with timer_context, _autocast(device, dtt_config.precision):
        predicted = predictor.predict(dtt_sample)
    predicted = predicted[0] if predicted.ndim == 3 else predicted
    predicted = predicted.detach().cpu().float()

    centers = {
        int(obj.mask_id): torch.as_tensor(obj.pc_center).cpu()
        + torch.as_tensor(obj.pc_scale).cpu() * predicted[index]
        for index, obj in enumerate(dtt_sample.objects) if not obj.is_background
    }
    del predictor, predicted
    geometry_rebase = GEOMETRY_CONTRACT
    gt_intrinsics = dtt_sample.metadata["gt_intrinsics"]

    masks = np.asarray(dtt_sample.metadata["selected_masks"])
    rgb = torch.as_tensor(dtt_sample.metadata["rgb"]).detach().cpu().float()
    da3_cameras = torch.as_tensor(
        dtt_sample.metadata["da3_camera_from_first"]
    ).detach().cpu().float()
    da3_intrinsics = torch.as_tensor(
        dtt_sample.metadata["da3_intrinsics"]
    ).detach().cpu().float()
    depth_height, depth_width = torch.as_tensor(depth).shape[-2:]
    image_height, image_width = rgb.shape[-2:]

    records_by_mask = {
        int(record.get("mask_id", -999999)): dict(record)
        for record in scene.get("objects", ())
    }
    objects: list[Any] = []
    for dtt_object in dtt_sample.objects:
        if bool(getattr(dtt_object, "is_background", False)):
            continue
        mask_id = int(getattr(dtt_object, "mask_id", -1))
        record = records_by_mask.get(mask_id)
        if record is None or mask_id not in centers:
            continue
        partial_da3 = torch.as_tensor(
            dtt_object.points_raw, dtype=torch.float32
        ).detach().cpu()
        if partial_da3.ndim != 2 or partial_da3.shape[-1] != 3 or len(partial_da3) < int(stage1_config.data.min_points):
            continue
        partial_da3 = filter_partial_cloud_contradictions(
            partial_da3,
            depth,
            masks,
            da3_cameras,
            da3_intrinsics,
            mask_id=mask_id,
            min_points=int(stage1_config.data.min_points),
        )
        predicted_center = centers[mask_id]
        partial_local, partial_scale = normalize_partial_by_predicted_center(
            partial_da3,
            predicted_center,
            bound=float(stage1_config.data.local_partial_bound),
        )

        anchors = torch.as_tensor(
            getattr(dtt_object, "anchor_points_first", partial_da3),
            dtype=torch.float32,
        ).cpu()
        anchor_local = (anchors - predicted_center[None]) / torch.as_tensor(partial_scale)
        points_by_view, features_by_view, visible_by_view = _feature_layout(
            getattr(dtt_object, "anchor_visual_views", None),
            getattr(dtt_object, "anchor_visible", None),
            getattr(dtt_object, "anchor_visual_mean", None),
            anchors=int(anchor_local.shape[0]),
            feature_dim=int(stage1_config.model.dino_feature_dim),
        )
        points_by_view = [anchor_local.clone() for _ in features_by_view]
        for view_index in range(len(points_by_view)):
            inside = torch.isfinite(points_by_view[view_index]).all(dim=-1) & (
                points_by_view[view_index].abs()
                <= float(stage1_config.data.local_clip_bound)
            ).all(dim=-1)
            visible_by_view[view_index] = visible_by_view[view_index].bool() & inside
        if not points_by_view or not any(bool(value.any()) for value in visible_by_view):
            continue

        visible_positions = [
            index for index, mask in enumerate(masks) if bool(np.any(mask == mask_id))
        ]
        if not visible_positions:
            continue
        object_masks = [
            torch.from_numpy((masks[index] == mask_id).astype(np.uint8))
            for index in visible_positions
        ]
        crop_intrinsics = resize_intrinsics(
            da3_intrinsics[visible_positions], (depth_height, depth_width),
            (image_height, image_width))
        states = image_geometry_states(
            torch.as_tensor(depth)[visible_positions], object_masks,
            da3_cameras[visible_positions], crop_intrinsics, predicted_center, partial_scale,
            image_size=tuple(rgb.shape[-2:]),
            bound=float(stage1_config.data.local_clip_bound),
            margin=float(stage1_config.data.free_space_margin),
            integer_pixel_centres=True,
        )
        crops = crop_object_views(
            rgb[visible_positions],
            object_masks,
            crop_intrinsics,
            output_size=int(stage1_config.data.image_size),
            states=states,
            integer_pixel_centres=True,
        )
        crop_maps, crop_prefixes = [], []
        with torch.inference_mode():
            for crop_batch in _chunks(
                list(range(len(crops.images))),
                int(config.inference.dino_crop_batch_size),
            ):
                patch, prefix = dataset.dino.trellis_tokens(crops.images[list(crop_batch)].to(device))
                crop_maps.append(patch.cpu())
                crop_prefixes.append(prefix.cpu())
        if not crop_maps:
            continue
        crop_maps_tensor = torch.cat(crop_maps, dim=0).to(
            dtype={"bf16": torch.bfloat16, "fp16": torch.float16}.get(
                str(stage1_config.train.precision).lower(), torch.float32
            )
        )
        prefix_tensor = torch.cat(crop_prefixes).to(crop_maps_tensor.dtype)
        image_tokens: list[torch.Tensor] = []
        camera_tokens: list[dict[str, torch.Tensor]] = []
        for local_index, crop_position in enumerate(crops.view_indices.tolist()):
            selected_position = visible_positions[int(crop_position)]
            image_tokens.append(crop_maps_tensor[local_index])
            camera_tokens.append(
                {
                    "intrinsic": crops.intrinsics[local_index].cpu(),
                    "camera_from_first": da3_cameras[selected_position].clone(),
                    "visible": torch.ones((), dtype=torch.bool),
                    "image_size": crops.image_size[local_index].cpu(),
                    "mask": crops.masks[local_index].cpu(),
                    "image_states": crops.states[local_index].cpu(),
                    "prefix_tokens": prefix_tensor[local_index],
                }
            )
        model = record.get("model", {})
        mesh_path = str(model.get("path", "")) if isinstance(model, Mapping) else str(model)
        prepared = PreparedObject(
            object_id=str(record.get("object_id", getattr(dtt_object, "object_id", "object"))),
            mask_id=mask_id,
            category=record.get("category", getattr(dtt_object, "category", None)),
            mesh_path=mesh_path,
            partial_da3=partial_da3,
            partial_local=torch.as_tensor(partial_local).float(),
            full_world=torch.empty((0, 3), dtype=torch.float32),
            full_da3=torch.empty((0, 3), dtype=torch.float32),
            full_local=torch.empty((0, 3), dtype=torch.float32),
            predicted_center_da3=predicted_center.float(),
            true_center_da3=None,
            partial_scale=torch.as_tensor(partial_scale, dtype=torch.float32),
            rho_s=rho,
            dino_points_by_view=points_by_view,
            dino_features_by_view=features_by_view,
            dino_visible_by_view=visible_by_view,
            image_tokens_by_view=image_tokens,
            camera_tokens_by_view=camera_tokens,
            target_valid=False,
            record=record,
        )
        prepared.known_free = depth_known_free(
            torch.as_tensor(depth), da3_cameras, da3_intrinsics,
            predicted_center, partial_scale,
            resolution=int(stage1_config.data.voxel_resolution),
            bound=float(stage1_config.data.local_clip_bound),
            margin=float(stage1_config.data.free_space_margin),
        ).cpu()
        prepared.world_inverse_view_position = geometry_view_index(masks, mask_id)
        prepared.geometry_rebase = geometry_rebase
        objects.append(prepared)
        if len(objects) >= int(config.inference.max_objects):
            break
    if not objects:
        raise RuntimeError(f"scene {task.scene_id} has no usable foreground instances")

    lightweight_dtt = SimpleNamespace(
        metadata={
            **inputs.depth.metadata,
            "selected_masks": masks,
            "da3_camera_from_first": da3_cameras,
            "da3_intrinsics": da3_intrinsics,
        }
    )
    metadata = {
        "rho_s": rho,
        "rho_source": rho_source,
        "depth_calibration": inputs.depth.metadata.get("depth_calibration"),
        "scene_units_in_meters": float(scene.get("scene", {}).get("units_in_meters", 1.0)),
        "distance_unit": scene.get("scene", {}).get("distance_unit", "metre"),
        "source": scene.get("source"),
        "gt_camera_from_first": np.asarray(gt_camera_from_first),
        "gt_intrinsics": np.asarray(gt_intrinsics),
        "da3_camera_from_first": da3_cameras,
        "da3_intrinsics": da3_intrinsics,
        "depth_source": config.inference.depth_source,
        "camera_source": config.depth.camera_source,
        "dtt_depth_source": config.inference.depth_source,
        "dtt_rho_s": dtt_rho,
        "geometry_rebase": geometry_rebase,
        "boundary_mask_filter_applied": False,
        "boundary_filtered_mask_ids": list(dtt_sample.metadata.get("filtered_background_mask_ids", ())),
        "background_mask_ids": list(dtt_sample.metadata.get("background_mask_ids", ())),
        "point_filtered_background_mask_ids": list(
            dtt_sample.metadata.get("point_filtered_background_mask_ids", ())
        ),
    }
    sample = Stage1SceneSample(
        scene_id=dtt_sample.scene_id,
        subset=dtt_sample.subset,
        view_indices=tuple(int(value) for value in dtt_sample.view_indices),
        objects=objects,
        dtt_sample=lightweight_dtt,
        scene=scene,
        frames=frames,
        first_from_world=first_from_world,
        world_from_first=world_from_first,
        metadata=metadata,
    )
    preparation = {
        "scene_id": sample.scene_id,
        "subset": sample.subset,
        "view_count": len(sample.view_indices),
        "view_indices": list(sample.view_indices),
        "view_selection": view_selection,
        "object_count": len(objects),
        "rho_s": rho,
        "rho_source": rho_source,
        "depth_calibration": inputs.depth.metadata.get("depth_calibration"),
        **{key: metadata[key] for key in (
            "depth_source", "dtt_depth_source", "dtt_rho_s", "geometry_rebase",
            "boundary_mask_filter_applied", "boundary_filtered_mask_ids",
        )},
        "distance_unit": metadata["distance_unit"],
        "source": metadata["source"],
    }
    # Explicit references allow the caller to free all frozen observation
    # models before loading the three large generative flows.
    del dtt_sample, dataset
    if model_cache is None or not model_cache.resident:
        _release_cuda()
    return stage1_config, sample, preparation
