"""DTT → Stage1 → Stage2 → Stage3, with an unsimplified mesh side channel."""

from pathlib import Path

import numpy as np

from .io import read_json, save_npz, write_json
from .lifecycle import record_coarse, record_observations, record_shape, record_surface
from .sources import save_observations


def run(config, task, scene_dir, device):
    from pipeline.datasets.scene import prepare_inputs, prepare_source
    from pipeline.methods import requirements
    from pipeline.methods.ours.model_utils import _stage2_configs
    from pipeline.methods.ours.observations import _prepare_scene_observations
    from pipeline.methods.ours.stage1 import _run_stage1
    from pipeline.methods.ours.stage2 import _run_stage2
    from pipeline.methods.ours.stage3 import _run_stage3_and_export
    from pipeline.runtime.timing import _InferenceTimer

    work = Path(scene_dir) / "artifacts/reconstruction"
    work.mkdir(parents=True, exist_ok=True)
    if (work / "summary.json").exists():
        summary = read_json(work / "summary.json")
        if summary.get("status") == "complete" and all(
            Path(r["world_glb"]).is_file() and Path(r["complete_mesh"]).is_file()
            for r in summary["objects"]
        ):
            return summary
    wall_timer = _InferenceTimer(device)
    cfg = config.pipeline_config(["art" if task.scene_id.startswith("art__") else "process"])
    with wall_timer.measure("source_loading"):
        source = prepare_source(cfg, task, work)
        write_json(work / "source_scene.json", source.scene)
    timer = _InferenceTimer(device)
    with wall_timer.measure("observations_including_loading"):
        inputs = prepare_inputs(source, requirements("ours"), cfg, task, device, timer)
        rgb, render_frames = save_observations(work, source.frames, inputs.rgb, inputs.instances)
        s2, s3 = _stage2_configs(cfg)
        s1, sample, prep = _prepare_scene_observations(
            cfg, task, work, device, timer, inputs
        )
    print(
        f"OBSERVATIONS {source.scene_id}: {len(sample.objects)} foreground objects",
        flush=True,
    )
    record_observations(scene_dir, sample)
    del inputs
    with wall_timer.measure("stage1_including_loading"):
        objects, c1 = _run_stage1(cfg, s1, sample, work, device, s2, timer)
    record_coarse(scene_dir, objects)
    print(
        f"STAGE1 {source.scene_id}: {len(objects)} nonempty coarse objects", flush=True
    )
    with wall_timer.measure("stage2_including_loading"):
        objects, c2 = _run_stage2(cfg, s2, objects, device, timer)
    record_shape(scene_dir, objects)
    print(f"STAGE2 {source.scene_id}: {len(objects)} shape latents", flush=True)
    meshes = {}

    def preserve_complete(obj, vertices, faces):
        world = vertices @ obj.object_to_world[:3, :3].T + obj.object_to_world[:3, 3]
        record_surface(scene_dir, obj, world, faces)
        path = Path(obj.output_dir) / "complete_mesh_world.npz"
        save_npz(path, vertices=world.astype(np.float32), faces=faces.astype(np.int32))
        meshes[int(obj.mask_id)] = str(path)
        print(
            f"COMPLETE_MESH object={obj.mask_id}: {len(vertices)} vertices, {len(faces)} triangles",
            flush=True,
        )

    with wall_timer.measure("stage3_including_loading_export"):
        records, c3 = _run_stage3_and_export(
            cfg, s3, objects, work, device, timer, decoded_mesh_sink=preserve_complete,
            export_combined_scene=False, overlap_export=True,
        )
    for record in records:
        record["complete_mesh"] = meshes[int(record["mask_id"])]
    write_json(
        work / "render_manifest.json",
        {
            "scene_id": source.scene_id,
            "subset": source.source_subset,
            "frames": render_frames,
        },
    )
    result = dict(
        status="complete",
        scene_id=source.scene_id,
        subset=source.subset,
        reference_geometry=True,
        view_indices=list(source.view_indices),
        view_selection=source.selection,
        objects=records,
        selected_rgb=rgb,
        checkpoints={"dtt": config.dtt, "stage1": c1, "stage2": c2, "stage3": c3},
        preparation=prep,
        depth_source="gt",
        camera_source="gt",
        complete_mesh_contract="full decoded surface, world metres +Z, before simplification",
        wall_breakdown_seconds=wall_timer.to_dict()["inference_breakdown_seconds"],
        **timer.to_dict(),
    )
    write_json(work / "summary.json", result)
    return result
