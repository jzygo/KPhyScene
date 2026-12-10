"""New Particulate 4200 inference in the generated mesh's world-aligned frame."""

import hashlib
import random

import numpy as np


GLOBAL_POINTS = 40000
DECODER_POINTS = 102400
ENCODER_POINTS = 32768


def _seed(scene_id, object_id):
    key = f"93:{scene_id}/{object_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % (2**31 - 1)


def _bbox(vertices):
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return (low + high) * 0.5, (high - low).max()


def _unit(axis):
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError(f"Invalid joint axis: {axis}")
    return (np.asarray(axis, dtype=np.float64) / length).tolist()


def _limits(values, scale=1):
    limits = np.asarray(values, dtype=np.float64) * scale
    if limits.shape != (2,) or not np.isfinite(limits).all():
        raise ValueError(f"Invalid joint limits: {values}")
    return limits.tolist()


def _set_limits(joint, key, limits):
    joint[key] = sorted(limits)
    if limits != joint[key]:
        joint[f"native_{key}"] = limits


def _decode_joints(native, part_per_face, centre, scale):
    from joint_decoder.particulate.articulation_utils import plucker_to_axis_point

    owners = np.zeros(len(part_per_face), dtype=np.int32)
    joints = []
    for part in np.unique(part_per_face):
        if part < 0:
            continue
        revolute = bool(native["is_part_revolute"][part])
        prismatic = bool(native["is_part_prismatic"][part])
        if not (revolute or prismatic):
            continue
        label = len(joints) + 1
        mode = "cylindrical" if revolute and prismatic else ("revolute" if revolute else "prismatic")
        axis, pivot = ((native["prismatic_axis"][part], np.zeros(3)) if not revolute
                       else plucker_to_axis_point(np.asarray(native["revolute_plucker"][part])))
        origin = np.asarray(pivot) * scale + centre
        if not np.isfinite(origin).all():
            raise ValueError(f"Invalid joint origin for part {part}")
        joint = dict(link=label, native_part_id=int(part), type=mode, axis=_unit(axis),
                     origin=origin.tolist())
        if revolute:
            _set_limits(joint, "range", _limits(native["revolute_range"][part]))
        if prismatic:
            translation = _limits(native["prismatic_range"][part], scale)
            if revolute:
                joint["translation_axis"] = _unit(native["prismatic_axis"][part])
                _set_limits(joint, "translation_range", translation)
            else:
                _set_limits(joint, "range", translation)
        owners[part_per_face == part] = label
        joints.append(joint)
    return owners, joints


class Particulate4200:
    def __init__(self, checkpoint, config, device):
        import torch
        from omegaconf import OmegaConf
        from joint_decoder.particulate.v3_encoder import DEFAULT_INFERENCE_WELD_TOLERANCE
        from joint_decoder.train import build_model

        self.device = device
        self.model = build_model(OmegaConf.load(config), initialize=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.to(device).eval()
        model = self.model
        if (model.v3_config is None or model.v3_config.data.num_points != ENCODER_POINTS
                or not model.pat_graph_config or DEFAULT_INFERENCE_WELD_TOLERANCE != 1e-6):
            raise ValueError("Expected the ours 4200 v3/PAT geometry configuration")
        model.v3_config.data.geometry_threads = 4
        model.pat_graph_config["geometry_threads"] = 4

    def predict(self, vertices, faces, scene_id, object_id):
        import torch
        import trimesh
        from joint_decoder.particulate.data_utils import sample_points
        from joint_decoder.particulate.postprocessing_utils import find_part_ids_for_faces
        from joint_decoder.particulate.v3_encoder import prepare_v3_geometry

        seed = _seed(scene_id, object_id)
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        centre, scale = _bbox(vertices)
        full = trimesh.Trimesh((vertices - centre) / scale, faces, process=False)
        valid = np.flatnonzero(full.area_faces > 0)
        mesh = trimesh.Trimesh(full.vertices, full.faces[valid], process=False)
        rng = np.random.default_rng(seed)

        def sample(count, return_index=False):
            result = trimesh.sample.sample_surface(mesh, count, seed=rng)
            return result if return_index else result[0]

        mesh.sample = sample
        global_points, _, _, _ = sample_points(mesh, GLOBAL_POINTS, 0.5)
        points, normals, _, face_ids = sample_points(mesh, DECODER_POINTS, 0.5)
        sample_centre, sample_scale = _bbox(np.vstack((global_points, points)))
        local_points = (points - sample_centre) / sample_scale
        geometry, graph = prepare_v3_geometry(
            (np.asarray(mesh.vertices) - sample_centre) / sample_scale,
            np.asarray(mesh.faces), local_points, face_ids, self.model.v3_config,
            self.model.pat_graph_config,
        )
        with torch.no_grad():
            native = self.model.infer(
                xyz=torch.as_tensor(local_points, dtype=torch.float32, device=self.device)[None],
                normals=torch.as_tensor(normals, dtype=torch.float32, device=self.device)[None],
                v3_geometry={k: v.to(self.device)[None] for k, v in geometry.items()},
                pat_graph_geometry=[{k: v.to(self.device) if torch.is_tensor(v) else v for k, v in graph.items()}],
                output_all_hyps=True, min_part_confidence=0.0,
            )[0]
        # Keep all faces in the strict connected-component vote. Remap sample
        # indices after excluding zero-area triangles from model preparation.
        full_ids = np.where(face_ids >= 0, valid[face_ids], -1)
        part_per_face = find_part_ids_for_faces(full, np.asarray(native["part_ids"], dtype=np.int64),
                                               full_ids, strict=True)
        owners, joints = _decode_joints(native, part_per_face, centre + sample_centre * scale, scale * sample_scale)
        return owners, joints, native["motion_hierarchy"]
