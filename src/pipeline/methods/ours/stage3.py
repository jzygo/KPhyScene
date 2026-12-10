"""Ours stage3 inference."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Sequence
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from functools import partial
import time
import numpy as np
from pipeline.config import PipelineConfig
from pipeline.runtime.timing import _InferenceTimer
from pipeline.runtime.io import _json_dump
import json
from .model_utils import _chunks, _autocast, _release_cuda, _load_checkpoint_into, _batched_visual_evidence, _sparse_cfg_rescale, _checkpoint_initialization

def _sample_stage3(model: Any, objects: Sequence[Any], device: Any, steps: int):
    import torch
    from multi_view_trellisv2_stage2.trellis import make_sparse_tensor

    coords, features = [], []
    for batch_index, obj in enumerate(objects):
        xyz = torch.as_tensor(obj.shape_coords, device=device, dtype=torch.int32)
        coords.append(torch.cat([torch.full_like(xyz[:, :1], batch_index), xyz], dim=1))
        features.append(torch.as_tensor(obj.shape_feats, device=device, dtype=torch.float32))
    coords4 = torch.cat(coords, dim=0)
    raw_shape = make_sparse_tensor(
        model.config, coords4, torch.cat(features), batch_size=len(objects)
    )
    shape = raw_shape.replace(model.normalize_feats(raw_shape.feats))
    latent = shape.replace(torch.randn_like(shape.feats))
    visual, cameras = _batched_visual_evidence(objects, device)
    condition = model.prepare_condition(
        visual, cameras,
        batch_size=len(objects), apply_dropout=False,
    )
    rescale_t = float(getattr(model.config.model, "rescale_t", 3.0))
    raw = torch.linspace(1.0, 0.0, int(steps) + 1, device=device)
    times = (rescale_t * raw / (1.0 + (rescale_t - 1.0) * raw)).tolist()
    interval = tuple(getattr(model.config.model, "guidance_interval", (0.6, 0.9)))
    strength = float(getattr(model.config.model, "guidance_strength", 1.0))
    for index in range(int(steps)):
        current = float(times[index])
        previous = float(times[index + 1])
        timestep = torch.full(
            (len(objects),), current * 1000.0, device=device, dtype=torch.float32
        )
        positive = model.forward_denoise(latent, timestep, condition, shape)
        velocity = positive
        if strength != 1.0 and float(interval[0]) <= current <= float(interval[1]):
            negative = model.forward_denoise(
                latent, timestep, condition, shape, unconditional=True
            )
            velocity = positive * strength + negative * (1.0 - strength)
            velocity = _sparse_cfg_rescale(model, latent, positive, velocity, current)
        latent = latent - (current - previous) * velocity
    return raw_shape, model.denormalize_texture_sparse(latent)


def _run_stage3_and_export(
    config: PipelineConfig,
    stage3_config: Any,
    objects: Sequence[Any],
    scene_dir: Path,
    device: Any,
    inference_timer: _InferenceTimer | None = None,
    *,
    decoded_mesh_sink=None,
    export_combined_scene: bool = True,
    overlap_export: bool = False,
    decoded_object_exporter=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode shape and PBR, passing both to the selected object exporter."""
    import torch
    import trimesh
    from multi_view_trellisv2_stage3.trellis import make_sparse_tensor

    skip_material = bool(config.inference.skip_material_inference)
    model = None
    components = None
    if skip_material:
        # Geometry is already represented by the stage2 shape SLat.  The
        # stage3 flow and texture decoder are appearance-only, so neither is
        # loaded in geometry-debug mode.
        from multi_view_trellisv2_stage3.trellis import load_shape_decoder

        shape_decoder = load_shape_decoder(stage3_config, device=device)
        checkpoint = {
            "path": str(Path(config.paths.stage3_checkpoint).expanduser()),
            "loaded": False,
            "skipped": True,
            "reason": "material inference disabled by inference.skip_material_inference",
        }
    else:
        from multi_view_trellisv2_stage3.model import PartialGeometryStage3
        from multi_view_trellisv2_stage3.trellis import load_visualization_components

        with _checkpoint_initialization():
            model = PartialGeometryStage3.from_config(stage3_config, device=device, load_weights=False)
        checkpoint = _load_checkpoint_into(model, config.paths.stage3_checkpoint)
        model.eval()
        with _checkpoint_initialization():
            components = load_visualization_components(stage3_config, device=device)
        shape_decoder = components.shape_decoder
    combined_scene = trimesh.Scene() if export_combined_scene and decoded_object_exporter is None else None
    export_object = decoded_object_exporter
    if export_object is None:
        export_object = partial(
            _export_decoded_object, config=config, stage3_config=stage3_config,
            skip_material=skip_material, decoded_mesh_sink=decoded_mesh_sink,
            combined_scene=combined_scene,
        )
    records: list[dict[str, Any]] = []
    pending = deque()
    with ThreadPoolExecutor(max_workers=1) if overlap_export else nullcontext() as pool:
        for object_batch in _chunks(objects, config.inference.instance_batch_size):
            shape_raw = texture_raw = None
            if not skip_material:
                timer_context = (
                    inference_timer.measure("stage3")
                    if inference_timer is not None
                    else nullcontext()
                )
                with timer_context, torch.inference_mode(), _autocast(
                    device, stage3_config.train.precision
                ):
                    shape_raw, texture_raw = _sample_stage3(
                        model, object_batch, device, int(config.inference.stage3_steps)
                    )
            # TRELLIS flows are trained/inferred under BF16 autocast, while the
            # official sparse VAE decoders load FP32 weights. In particular,
            # spconv on Ampere cannot tune several decoder kernels when an outer
            # BF16 autocast is active ("can't find suitable algorithm for 0").
            # Decode explicitly in the components' native FP32 domain.
            timer_context = (
                inference_timer.measure("stage3_decode")
                if inference_timer is not None
                else nullcontext()
            )
            with torch.inference_mode(), timer_context:
                # The official FDG mesh conversion is not batch-safe: it splits
                # per-sample decoder features but still passes all batch coords.
                # Keep flow inference batched, then reconstruct one SparseTensor
                # per object for shape and (when enabled) texture decoding.
                decoded_meshes = []
                decoded_pbr = []
                for batch_index, obj in enumerate(object_batch):
                    if skip_material:
                        shape_coords = torch.as_tensor(
                            obj.shape_coords, device=device, dtype=torch.int32
                        )
                        shape_features = torch.as_tensor(
                            obj.shape_feats, device=device, dtype=torch.float32
                        )
                        texture_coords = None
                    else:
                        shape_selected = shape_raw.coords[:, 0].long() == batch_index
                        texture_selected = texture_raw.coords[:, 0].long() == batch_index
                        shape_coords = shape_raw.coords[shape_selected, 1:]
                        texture_coords = texture_raw.coords[texture_selected, 1:]
                        if not torch.equal(shape_coords, texture_coords):
                            raise RuntimeError(
                                "stage3 texture and shape sparse coordinates differ "
                                f"for batch item {batch_index}"
                            )
                        shape_features = shape_raw.feats[shape_selected].float()
                    if not len(shape_coords):
                        raise RuntimeError(
                            f"stage3 produced no sparse shape tokens for batch item {batch_index}"
                        )
                    shape_decode = make_sparse_tensor(
                        stage3_config,
                        shape_coords,
                        shape_features,
                        batch_size=1,
                    )
                    meshes, subdivisions = shape_decoder(
                        shape_decode, return_subs=True
                    )
                    decoded_meshes.append(meshes[0])
                    if skip_material:
                        decoded_pbr.append(None)
                    else:
                        texture_decode = make_sparse_tensor(
                            stage3_config,
                            texture_coords,
                            texture_raw.feats[texture_selected].float(),
                            batch_size=1,
                        )
                        decoded_pbr.append(
                            components.texture_decoder(
                                texture_decode, guide_subs=subdivisions
                            ) * 0.5
                            + 0.5
                        )
            for obj, mesh, pbr in zip(object_batch, decoded_meshes, decoded_pbr):
                if pbr is None:
                    pbr_coords = np.empty((0, 3), dtype=np.int32)
                    pbr_attrs = np.empty((0, 6), dtype=np.float32)
                else:
                    pbr_coords = pbr.coords[:, 1:].detach().cpu().numpy()
                    pbr_attrs = pbr.feats.detach().float().cpu().clamp(0, 1).numpy()
                vertices = mesh.vertices.detach().float().cpu().numpy()
                faces = mesh.faces.detach().cpu().numpy()
                args = (obj, vertices, faces, pbr_coords, pbr_attrs)
                if pool is None:
                    records.append(export_object(*args))
                else:
                    # At most two CPU meshes are queued; never retain a scene's
                    # full decoded surfaces or CUDA tensors while writing assets.
                    if len(pending) >= 2:
                        records.append(pending.popleft().result())
                    pending.append(pool.submit(export_object, *args))
            del shape_raw, texture_raw, decoded_meshes, decoded_pbr
        while pending:
            records.append(pending.popleft().result())
    if not records:
        raise RuntimeError("stage3 produced no exportable objects")
    if combined_scene is not None:
        combined_scene.export(scene_dir / "predicted_scene.glb")
    del model, components
    _release_cuda()
    return records, checkpoint


def _export_decoded_object(obj, vertices, faces, pbr_coords, pbr_attrs, *,
                           config, stage3_config, skip_material,
                           decoded_mesh_sink, combined_scene):
    """CPU-only export; safe to overlap with the next object's CUDA work."""
    from pipeline.artifacts.exporter import add_scene, debug_material_color, pbr_mesh_scene

    started = time.perf_counter()
    if decoded_mesh_sink is not None:
        # Preserve the complete decoder surface before UV unwrapping,
        # simplification, or material export changes its topology.
        decoded_mesh_sink(obj, vertices, faces)
    root = Path(obj.output_dir)
    world_scene = pbr_mesh_scene(
        vertices,
        faces,
        pbr_coords,
        pbr_attrs,
        resolution=int(stage3_config.data.shape_resolution),
        decimation_target=int(config.export.decimation_target),
        texture_size=int(config.export.texture_size),
        neutral_material=skip_material,
        neutral_material_color=(
            debug_material_color(int(obj.mask_id))
            if skip_material
            else None
        ),
    )
    world_scene.apply_transform(np.asarray(obj.object_to_world, dtype=np.float64))
    world_path = root / "object_world.glb"
    world_scene.export(world_path)
    if combined_scene is not None:
        add_scene(
            combined_scene,
            world_scene,
            prefix=f"object_{int(obj.mask_id):05d}",
        )
    record = {
        "mask_id": int(obj.mask_id),
        "object_id": str(obj.object_id),
        "category": obj.category,
        "directory": str(root),
        "world_glb": str(world_path),
        "local_vertices": int(len(vertices)),
        "local_faces": int(len(faces)),
        "shape_tokens": int(len(obj.shape_coords)),
        "decoded_pbr_tokens": int(len(pbr_coords)),
        "material_source": (
            "neutral_debug" if skip_material else "stage3_inferred_pbr"
        ),
        "object_to_world": np.asarray(obj.object_to_world).tolist(),
    }
    transform_metadata = json.loads((root / "transform.json").read_text(encoding="utf-8"))
    transform_metadata.update(record)
    _json_dump(root / "transform.json", transform_metadata)
    record["export_seconds"] = time.perf_counter() - started
    return record
