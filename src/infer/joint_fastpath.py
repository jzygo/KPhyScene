"""Exact early exit implied by the checkpoint's strict component voting.

If surface samples touch only one edge-connected component, strict voting
assigns that component one dominant label and propagates it to every unsampled
component. MeshGeometry remaps that sole label to zero. The relation graph then
has one node and no edges: no learned logits can create a joint. This is a
consequence of the existing decoder, not a heuristic for declaring objects rigid.
"""
import numpy as np


def forced_rigid_prediction(vertices, faces, config, *, seed):
    if getattr(config, "stage", None) != "stage2":
        return None
    import trimesh
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation_v3.augmentation import normalize_mesh
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation_v3.sampling import sample_surface
    from multi_view_trellisv2_stage2_joint_decoder.stage1.postprocessing import face_connected_components
    from multi_view_trellisv2_stage2_joint_decoder.inference import controllers_from_prediction, position_arrays
    from multi_view_trellisv2_stage2_joint_decoder.stage2.model import CONTRACT

    if getattr(getattr(config, 'parameter_decoder', None), 'position_readout', 'coupled_affine') == 'separate_tokens':
        from multi_view_trellisv2_stage2_joint_decoder.stage2.legacy import CONTRACT
    elif getattr(getattr(config, 'parameter_decoder', None), 'position_readout', 'coupled_affine') == 'coupled_affine':
        from multi_view_trellisv2_stage2_joint_decoder.stage2.model import AFFINE_CONTRACT as CONTRACT

    local, frame = normalize_mesh(vertices, bound=config.data.canonical_bound, source_up_axis="+Z")
    faces = np.asarray(faces)
    _, sampled_faces = sample_surface(local, faces, config.data.num_points, np.random.default_rng(seed))
    mesh = trimesh.Trimesh(local, faces, process=False)
    components = face_connected_components(mesh)
    if len(components) != 1:
        owner = np.empty(len(faces), np.int64)
        for index, component in enumerate(components):
            owner[component] = index
        if len(np.unique(owner[sampled_faces])) != 1:
            return None

    forest = dict(parents=np.array([-1], np.int64), types=np.array([-1], np.int64),
                  confidence=np.zeros(1, np.float32))
    rig = controllers_from_prediction(dict(forest=forest, joint_parameters=[]))
    face_labels = np.zeros(len(faces), np.int64)
    vertex_labels = np.zeros(len(local), np.int64)
    return dict(
        contract=CONTRACT, vertices=local, faces=faces,
        local_from_asset=np.asarray(frame["local_from_asset"]),
        asset_from_local=np.asarray(frame["asset_from_local"]),
        face_owner=np.full(len(faces), -1, np.int64),
        vertex_part_ids=vertex_labels, vertex_group_ids=vertex_labels,
        face_part_ids=face_labels, face_group_ids=face_labels,
        part_groups=np.zeros(1, np.int64), group_parents=forest["parents"],
        group_types=forest["types"], candidate_edges=np.empty((0, 2), np.int64),
        edge_flags=np.empty((0, 3), np.float32), relation_probabilities=np.empty((0, 4), np.float32),
        relation_classes=np.array(["none", "parent", "child", "rigid"]),
        motion_type_classes=np.array(["revolute", "prismatic"]),
        motion_type_group_pairs=np.empty((0, 2), np.int64),
        motion_type_probabilities=np.empty((0, 2), np.float32),
        controllers=rig, **position_arrays([],representation=getattr(getattr(config,'parameter_decoder',None),'position_readout',None)),
        shortcut="strict_single_sampled_component",
    )
