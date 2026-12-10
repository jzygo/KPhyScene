"""Decode joints and cache per-object surfaces and controllers."""

import gc
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .io import file_identity, read_json, save_npz, signature, write_json
from .particulate4200 import Particulate4200
from .sources import world_mesh


# Bump when the saved inference contract changes. Never reuse legacy controllers.
ARTIFACT_VERSION = 5
PARTICULATE_CONTRACT = "particulate4200_world_v2"
DECODE_ARRAYS = (
    "local_from_asset", "asset_from_local", "face_owner", "vertex_part_ids",
    "face_part_ids", "face_group_ids", "vertex_group_ids", "part_groups",
    "group_parents", "group_types", "candidate_edges", "edge_flags",
    "relation_probabilities", "relation_classes", "motion_type_classes",
    "motion_type_group_pairs", "motion_type_probabilities",
    "position_group_pairs", "position_candidates", "position_valid",
    "position_probability", "position_index",
    "position_output_pivot", "position_postprocessed",
)


def load_decoder(checkpoint, device):
    from multi_view_trellisv2_stage2_joint_decoder.inference import load_model

    # The loader restores the frozen Stage1 encoder and strictly loads Stage2.
    # Legacy axis-head migration is intentionally disabled for inference.
    model, cfg, payload = load_model(checkpoint, device)
    if cfg.stage != "stage2" or cfg.train.stage != "joint":
        raise ValueError("joint reconstruction requires a Stage2 joint checkpoint")
    return model, cfg, {
        "checkpoint": file_identity(checkpoint), "step": payload["step"],
        "architecture": payload["architecture"], "contract": payload["contract"],
        "source_config": payload["config"],
        "encoder_checkpoint": file_identity(cfg.encoder.stage1_checkpoint),
        "postprocessing": asdict(cfg.postprocessing),
        "artifact_version": ARTIFACT_VERSION,
    }


def decoder_identity(checkpoint):
    """Read mmap metadata without constructing a model for a completed resume."""
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    from multi_view_trellisv2_stage2_joint_decoder.config import config_from_dict
    from multi_view_trellisv2_stage2_joint_decoder.inference import configure_postprocessing
    cfg=config_from_dict(payload['config'])
    configure_postprocessing(cfg,'auto')
    return {
        "checkpoint": file_identity(checkpoint),
        "encoder_checkpoint": file_identity(payload["config"]["encoder"]["stage1_checkpoint"]),
        "artifact_version": ARTIFACT_VERSION,
        "postprocessing": asdict(cfg.postprocessing),
    }


def _predict_particulate(model, vertices, faces, scene_id, object_id, *, generated):
    cutting = None
    if generated:
        from .mesh_cut import cut_mesh

        vertices, faces, cutting = cut_mesh(vertices, faces)
    owners, joints, hierarchy = model.predict(vertices, faces, scene_id, object_id)

    # Blender's FK uses single-axis controllers. A cylindrical link slides
    # first and then rotates, matching the USD articulation.
    controllers = []
    link_to_controller = np.full(len(joints) + 1, -1, dtype=np.int32)
    for joint in joints:
        parent = -1
        if joint["type"] == "cylindrical":
            parent = len(controllers)
            controllers.append((1, joint["translation_axis"], joint["origin"],
                                joint["translation_range"], -1))
        link_to_controller[joint["link"]] = len(controllers)
        controllers.append((int(joint["type"] == "prismatic"), joint["axis"],
                            joint["origin"], joint["range"], parent))
    types, axes, pivots, ranges, parents = zip(*controllers) if controllers else ((), (), (), (), ())
    ranges = np.asarray(ranges, dtype=np.float64).reshape(-1, 2)
    # The input mesh represents zero motion at the closest admissible position.
    ranges -= np.clip(0.0, ranges[:, :1], ranges[:, 1:])
    rig = dict(types=np.asarray(types, dtype=np.int32), axes=np.asarray(axes).reshape(-1, 3),
               pivots=np.asarray(pivots).reshape(-1, 3), parents=np.asarray(parents, dtype=np.int32),
               ranges=ranges, limit_kind=np.zeros(len(types), dtype=np.int32),
               range_status=np.full(len(types), "estimate"))
    return dict(vertices=vertices, faces=faces, asset_from_local=np.eye(4),
                face_owner=link_to_controller[owners], link_face_ids=owners, controllers=rig,
                contract=PARTICULATE_CONTRACT, joints=joints, native_motion_hierarchy=hierarchy,
                postprocessing={"strict": True, "cut": cutting})


def run(config, reconstruction, scene_dir, device):
    import torch

    scene_dir = Path(scene_dir)
    source = read_json(scene_dir / "artifacts/reconstruction/source_scene.json")
    scene_id = reconstruction.get("scene_id") or source.get("scene_id") or scene_dir.name
    records = {int(row["mask_id"]): row for row in source["objects"]}
    references = reconstruction.get("reference_geometry", False)
    inputs = [(obj, truth) for truth in ((False, True) if references else (False,))
              for obj in reconstruction["objects"]]
    result = {}
    for variant, checkpoint in config.joints.items():
        root = scene_dir / "artifacts/joints" / variant
        joint_config = config.joint_config_path(checkpoint)
        if joint_config is None:
            from multi_view_trellisv2_stage2_joint_decoder.inference import predict_from_mesh

            identity = decoder_identity(checkpoint)
            decode_arrays = DECODE_ARRAYS
        else:
            identity = {"checkpoint": file_identity(checkpoint), "config": file_identity(joint_config),
                        "contract": PARTICULATE_CONTRACT}
            decode_arrays = ("asset_from_local", "face_owner", "link_face_ids")
        cache_identity = dict(identity)
        model = None
        outputs = {truth: {"objects": {}, "surfaces": {}} for truth in (False, True)}
        try:
            for obj, truth in inputs:
                mid = int(obj["mask_id"])
                record = records[mid] if truth else None
                mesh_input = record["model"]["path"] if truth else obj["complete_mesh"]
                input_surface = "ground_truth_mesh" if truth else "complete_decoded_mesh"
                object_root = root / "ground_truth" if truth else root
                path = object_root / f"object_{mid:05d}.npz"
                # Normalization is checkpoint-owned; never share stale surfaces
                # between different decoder variants or mesh revisions.
                surface = object_root / "surfaces" / path.name
                metadata_path = path.with_suffix(".json")
                object_id = str(obj.get("object_id", records[mid].get("object_id", mid)))
                sampling = ({"scene_id": scene_id, "object_id": object_id} if joint_config is not None
                            else {"seed": config.seed + mid})
                contract = signature({
                    **cache_identity, "mesh": file_identity(mesh_input),
                    **sampling, "source_up_axis": "+Z",
                    **({"record": record, "subset": source["subset"]} if truth else {}),
                })
                previous = read_json(metadata_path) if metadata_path.is_file() else {}
                if (previous.get("signature") == contract
                        and path.is_file() and surface.is_file()):
                    identity.update(previous["identity"])
                    print(f"JOINT {variant} {input_surface} object={mid} cached", flush=True)
                else:
                    if model is None:
                        if joint_config is not None:
                            model = Particulate4200(checkpoint, joint_config, device)
                        else:
                            model, cfg, loaded_identity = load_decoder(checkpoint, device)
                            identity.update(loaded_identity)
                    start = time.perf_counter()
                    if truth:
                        vertices, faces = world_mesh(record, source["subset"])
                    else:
                        with np.load(mesh_input, allow_pickle=False) as mesh:
                            vertices, faces = mesh["vertices"], mesh["faces"]
                    if joint_config is not None:
                        decoded = _predict_particulate(model, vertices, faces, scene_id, object_id,
                                                      generated=not truth)
                    else:
                        from .joint_fastpath import forced_rigid_prediction

                        decoded = forced_rigid_prediction(vertices, faces, cfg, seed=config.seed + mid)
                        if decoded is None:
                            with torch.inference_mode():
                                decoded = predict_from_mesh(
                                    model, vertices, faces, cfg,
                                    seed=config.seed + mid, source_up_axis="+Z",
                                )
                    save_npz(surface, vertices=decoded["vertices"], faces=decoded["faces"])
                    arrays = {key: decoded[key] for key in decode_arrays}
                    arrays.update({f"rig_{k}": v for k, v in decoded["controllers"].items()})
                    save_npz(path, **arrays)
                    elapsed = time.perf_counter() - start
                    # Metadata is the last, atomic commit for this object.
                    write_json(metadata_path, {
                        "signature": contract, "mask_id": mid, "identity": identity,
                        "checkpoint": checkpoint, "mesh_input": mesh_input,
                        "surface": str(surface), "input_surface": input_surface,
                        "controllers": decoded["controllers"], "contract": decoded["contract"],
                        "source_up_axis": "+Z", "asset_from_local": decoded["asset_from_local"],
                        "seconds": elapsed,
                        "shortcut": decoded.get("shortcut"),
                        "postprocessing": decoded.get("postprocessing", identity.get("postprocessing")),
                        **{key: decoded[key] for key in ("joints", "native_motion_hierarchy") if key in decoded},
                    })
                    print(f"JOINT {variant} {input_surface} object={mid} joints={len(decoded['controllers']['parents'])} "
                          f"seconds={elapsed:.3f}", flush=True)
                    del decoded, arrays
                outputs[truth]["objects"][str(mid)] = str(path)
                outputs[truth]["surfaces"][str(mid)] = str(surface)
            result[variant] = {"identity": identity, **outputs[False]}
            if references:
                result[variant]["ground_truth"] = outputs[True]
            write_json(root / "index.json", result[variant])
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return result
