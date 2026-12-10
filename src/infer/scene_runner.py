"""Reconstruct scene captures and publish the scene and its inference assets."""

from dataclasses import replace
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .config import DEFAULT_STAGE1_CHECKPOINT
from .io import read_json, save_npz, write_json
from .runner import check_paths, execute_stage, postprocess_stages
from .scene_input import load_scene_inputs
from .sources import save_observations


def pipeline_config(path=None, materials=False):
    from pipeline.config import PipelineConfig, load_config

    if path is None:
        # The repository's local pipeline YAMLs are ignored by git. Keep the
        # ours_art preset usable on a checkout without those local files.
        path = Path(__file__).resolve().parents[1] / "pipeline/configs/ours_art.yaml"
        if path.is_file():
            config = load_config(path)
        else:
            config = PipelineConfig()
            checkpoints = Path("/data/jizy/phys_world_outputs")
            config.paths.dtt_checkpoint = str(checkpoints / "depth_to_translation_v2_multi_view/checkpoint_00054500.pt")
            config.paths.stage2_checkpoint = str(checkpoints / "multi_view_trellisv2_stage2/checkpoint_00000600.pt")
            config.paths.stage3_checkpoint = str(checkpoints / "multi_view_trellisv2_stage3_v3/checkpoint_00002800.pt")
            config.inference.seed = 20260928
        config.paths.stage1_checkpoint = DEFAULT_STAGE1_CHECKPOINT
    else:
        config = load_config(path)
    config.method = "ours"
    config.inference.subsets = ["art"]
    config.inference.skip_material_inference = not materials
    config.depth.camera_source = "gt"
    config.render.enabled = False
    config.alignment.enabled = False
    return config


def _log(message):
    print(message, flush=True)


def reconstruct(scene_id, captures, config, work, device, architecture, *, physics):
    """Call the Art DTT and generation stages, with one resident model per phase."""
    import torch

    from depth_to_translation.data import _normalize_background_registry
    from multi_view_trellisv2_common.da3 import DepthAnything3Runner
    from pipeline.contracts import MethodInputs, SceneTask
    from pipeline.methods.ours.model_utils import _release_cuda, _stage2_configs
    from pipeline.methods.ours.observations import _prepare_scene_observations
    from pipeline.methods.ours.runtime_cache import InferenceResources
    from pipeline.methods.ours.stage1 import _run_stage1
    from pipeline.methods.ours.stage2 import _run_stage2
    from pipeline.methods.ours.stage3 import _export_decoded_object, _run_stage3_and_export
    from .scene_assets import static_geometry
    from .scene_depth import prepare_depth

    torch.manual_seed(int(config.inference.seed))
    cache = InferenceResources(device=device)
    stage2, stage3 = _stage2_configs(config)
    capture_data = []
    da3 = None
    registry, selected_rgb, render_frames = {}, [], []
    for capture_index, capture in enumerate(captures):
        source, rasters = capture.load()
        foreground = [r for r in _normalize_background_registry(source.scene["objects"]) if not r["is_background"]]
        names = {r["object_id"] for r in foreground}
        if not names or len(names) > config.inference.max_objects:
            raise ValueError(f"Expected 1–{config.inference.max_objects} foreground objects in {capture.scene_id}")
        if names & registry.keys() or len(names) != len(foreground):
            raise ValueError(f"Visible object IDs must be unique across captures: {capture.scene_id}")

        masks = np.zeros_like(rasters.instances)
        for obj in foreground:
            source_id = int(obj["mask_id"])
            global_id = source_id if len(captures) == 1 else len(registry) + 1
            registry[obj["object_id"]] = dict(obj, mask_id=global_id, capture=capture_index,
                                             source_mask_id=source_id)
            masks[rasters.instances == source_id] = global_id
        frames = [dict(frame, view_index=len(render_frames) + index)
                  for index, frame in enumerate(source.frames)]
        rgbs, views = save_observations(work, frames, rasters.rgb, masks)
        selected_rgb.extend(rgbs)
        render_frames.extend(views)

        _log(f"Depth {capture.scene_id}: {capture.depth_source}, {len(capture.frames)} views")
        if da3 is None and capture.depth_source == "da3":
            da3 = DepthAnything3Runner(config.depth.da3_checkpoint, device, config.depth.precision,
                                       parameter_dtype=config.depth.parameter_dtype, head_chunk_size=4)
        depth = prepare_depth(source, rasters, device, da3)
        capture_data.append((source, rasters, depth, names))
    del da3
    _release_cuda()

    samples = []
    for index, (source, rasters, depth, names) in enumerate(capture_data):
        _log(f"DTT {source.scene_id}")
        task = SceneTask(index, source.scene_id, len(source.frames), config.inference.seed)
        capture_config = replace(config, inference=replace(config.inference, depth_source=depth.source))
        root = work / f"capture_{index:04d}"
        root.mkdir()
        inputs = MethodInputs(source, rgb=rasters.rgb, depth=depth, instances=rasters.instances)
        stage1, sample, _ = _prepare_scene_observations(
            capture_config, task, root, device, inputs=inputs, model_cache=cache, frame_source=rasters)
        if (missing := names - {obj.object_id for obj in sample.objects}):
            raise RuntimeError(f"{source.scene_id} has insufficient valid observations for {sorted(missing)}")
        samples.append((stage1, sample, capture_config, root))
    del capture_data, inputs, depth, rasters
    cache.clear()
    _release_cuda()

    coarse = []
    for stage1, sample, capture_config, root in samples:
        _log(f"Stage1 {sample.scene_id}")
        objects, checkpoint1 = _run_stage1(
            capture_config, stage1, sample, root, device, stage2, model_cache=cache)
        if (missing := {obj.object_id for obj in sample.objects} - {obj.object_id for obj in objects}):
            raise RuntimeError(f"{sample.scene_id} generated empty Stage1 geometry for {sorted(missing)}")
        coarse.extend(objects)
    del samples, objects, sample
    cache.clear()
    _release_cuda()

    _log(f"Stage2 {len(coarse)} objects")
    objects, checkpoint2 = _run_stage2(config, stage2, coarse, device)
    del coarse
    _log(f"Stage3 {len(objects)} objects")

    def preserve_surface(obj, vertices, faces, pbr_coords, pbr_attrs):
        root = Path(obj.output_dir)
        record = _export_decoded_object(
            obj, vertices, faces, pbr_coords, pbr_attrs, config=config, stage3_config=stage3,
            skip_material=config.inference.skip_material_inference, decoded_mesh_sink=None, combined_scene=None,
        )
        matrix = np.asarray(record["object_to_world"], dtype=np.float64)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0:
            raise ValueError(f"Invalid world transformation for {obj.object_id}")
        world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        mesh = root / "complete_mesh_world.npz"
        save_npz(mesh, vertices=world.astype(np.float32), faces=faces.astype(np.int32))
        if len(pbr_coords):
            save_npz(root / "pbr.npz", coords=pbr_coords, attrs=pbr_attrs)
        identity = registry[obj.object_id]
        return dict(record, mask_id=identity["mask_id"], source_mask_id=identity["source_mask_id"],
                    capture=identity["capture"], complete_mesh=str(mesh),
                    world_bounds=np.stack((world.min(axis=0), world.max(axis=0))),
                    shape_resolution=int(stage3.data.shape_resolution))

    records, checkpoint3 = _run_stage3_and_export(
        config, stage3, objects, work, device, export_combined_scene=False, overlap_export=True,
        decoded_object_exporter=preserve_surface,
    )
    checkpoints = dict(dtt=config.paths.dtt_checkpoint, stage1=checkpoint1, stage2=checkpoint2, stage3=checkpoint3)
    if any(c.depth_source == "da3" for c in captures):
        checkpoints["da3"] = config.depth.da3_checkpoint
    summary = dict(
        status="complete", scene_id=scene_id, subset="art", objects=records, checkpoints=checkpoints,
        selected_rgb=selected_rgb, view_indices=[frame["view_index"] for frame in render_frames],
        architecture=static_geometry(architecture, records, add_floor=physics),
    )
    write_json(work / "source_scene.json", dict(scene_id=scene_id, subset="art", objects=list(registry.values())))
    write_json(work / "render_manifest.json", dict(scene_id=scene_id, subset="art", frames=render_frames))
    write_json(work / "summary.json", summary)
    return summary


def run_scene(args, options):
    scene_id, captures, architecture = load_scene_inputs(args.input, ignore_depth=args.without_depth)
    stages = postprocess_stages(options, reference=False)
    if args.dry_run:
        for capture in captures:
            source, _ = capture.load()
            count = sum(not obj["is_background"] for obj in source.scene["objects"])
            _log(f"{capture.scene_id}  views={len(capture.frames)}  objects={count}  depth={capture.depth_source}")
        _log(f"Stages: reconstruct, {', '.join(stages)}, USD export")
        return 0

    output = Path(options.output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    check_paths(options, stages)
    config = pipeline_config(args.pipeline_config, not options.no_mat)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable on GPU {args.gpu}")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        work = Path(temporary)
        reconstruction = work / "artifacts/reconstruction"
        reconstruction.mkdir(parents=True)
        result = work / "result"
        result.mkdir()
        summary = reconstruct(scene_id, captures, config, reconstruction, device, architecture,
                              physics=options.optimize_physics)
        identity = work / "artifacts/run.json"
        write_json(identity, dict(config=options.to_dict(), scene_dir=str(work)))
        for stage in stages:
            _log(f"START {scene_id} {stage} GPU {args.gpu}")
            code, seconds, log = execute_stage(options, identity, work, stage, args.gpu)
            if code:
                isaac = work / "artifacts/physics/work/isaac.log"
                detail = f"\n{isaac.read_text(errors='replace')[-3000:]}" if stage == "physics" and isaac.is_file() else ""
                raise RuntimeError(f"{stage} failed ({code}):\n{log.read_text(errors='replace')[-5000:]}{detail}")
            _log(f"DONE {scene_id} {stage} ({seconds:.1f}s)")

        from .scene_assets import finish_scene
        from .validation import validate_scene

        deliverables = validate_scene(options, work)
        finish_scene(captures, summary, work, result, options)
        for name in deliverables["files"]:
            (work / name).rename(result / name)
        write_json(result / "deliverables.json", deliverables)
        if options.optimize_physics:
            shutil.copy2(work / "artifacts/physics/result.json", result / "physics.json")
            shutil.copy2(work / "artifacts/physics/object_states.json", result / "physics_object_states.json")
        if output.exists():
            raise FileExistsError(f"Output directory was created during inference: {output}")
        result.rename(output)
    _log(f"Complete: {output / 'scene.usdc'}")
    return 0
