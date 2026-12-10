#!/usr/bin/env python3
"""Compare PartField and a fixed VecSetX part-embedding checkpoint on shared points."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
PROJECT_SRC = REPO.parent
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '3')
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path[:0] = [str(PROJECT_SRC),
               '/home/jizy/project/phys_world/joint_data/unify_form']

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import torch
import trimesh

from run_unified import write_json


def cluster_embeddings(embedding, gt, fit_ids):
    embedding = np.asarray(embedding, dtype=np.float32)
    embedding = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
    k = len(np.unique(gt))
    fit = KMeans(n_clusters=k, n_init=5, random_state=93, max_iter=300)
    with threadpool_limits(limits=8):
        fit.fit(embedding[fit_ids])
        labels = fit.predict(embedding).astype(np.int32)
    overlap = np.bincount(gt * k + labels, minlength=k * k).reshape(k, k)
    rows, columns = linear_sum_assignment(-overlap)
    mapping = np.zeros(k, dtype=np.int32)
    mapping[columns] = rows
    aligned = mapping[labels]
    ious = []
    for part in range(k):
        a, b = gt == part, aligned == part
        ious.append(float(np.sum(a & b) / np.sum(a | b)))
    metrics = dict(ari=float(adjusted_rand_score(gt, labels)),
                   nmi=float(normalized_mutual_info_score(gt, labels)),
                   matched_point_accuracy=float(np.mean(aligned == gt)),
                   matched_part_miou=float(np.mean(ious)), per_part_iou=ious,
                   k=k, actual_clusters=len(np.unique(labels)),
                   kmeans_iterations=int(fit.n_iter_))
    return labels, aligned, metrics


def load_v2(checkpoint, expected_step=7000):
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation import CONTRACT
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.config import load_config
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.model import PartAutoEncoder
    # Map the container but only read model tensors, not its multi-GB optimizer state.
    payload = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    if payload.get('contract') != CONTRACT or payload.get('step') != expected_step:
        raise ValueError(f'Expected the requested v2 checkpoint at step {expected_step}')
    config = load_config()
    for section, values in payload['config'].items():
        for key, value in values.items():
            setattr(getattr(config, section), key, value)
    config.validate()
    model = PartAutoEncoder(config.model, config.data.num_points).cuda().eval()
    model.load_state_dict(payload['model'], strict=True)
    del payload
    return model, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate'))
    parser.add_argument('--checkpoint', type=Path, default=Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00007000.pt'))
    parser.add_argument('--stage', choices=['infer', 'render', 'all'], default='all')
    parser.add_argument('--render-workers', type=int, default=2)
    args = parser.parse_args()
    output = args.root_output / 'segmentation_comparison'
    output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('infer', 'all'):
        from cached_motion import CachedMotion
        from joint_decoder.partfield_utils import get_partfield_model, obtain_partfield_feats
        from multi_view_trellisv2_common.art_dataset import asset_validation_split
        from multi_view_trellisv2_common.training_runtime import autocast_context
        from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.augmentation import normalize_mesh
        from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.sampling import sample_surface

        torch.set_num_threads(8)
        selection = json.loads((args.root_output / 'selection.json').read_text())
        dataset = Path(selection['dataset_root'])
        print('Loading the exact step-7000 v2 model...', flush=True)
        v2, config = load_v2(args.checkpoint)
        print('Loading Particulate\'s PartField model...', flush=True)
        partfield = get_partfield_model(device='cuda')
        protocol = dict(
            checkpoint=str(args.checkpoint), checkpoint_step=7000,
            checkpoint_bytes=args.checkpoint.stat().st_size,
            checkpoint_mtime_ns=args.checkpoint.stat().st_mtime_ns,
            partfield_checkpoint=str(REPO / 'PartField/model/model_objaverse.ckpt'),
            source_selection=str(args.root_output / 'selection.json'),
            selection_sha256=hashlib.sha256((args.root_output / 'selection.json').read_bytes()).hexdigest(),
            sample_count=32, seed=42, shared_query_points=8192,
            partfield_encoder_points=40000, v2_encoder_points=8192,
            partfield_feature_dim=448, v2_feature_dim=16,
            geometry='full original unified delivered mesh; same Z-up orientation as motion run; no decimation',
            sampling='area-uniform; exactly the same 8192 XYZ samples queried by both models',
            feature_normalization='L2 normalize each feature vector for both methods',
            clustering='KMeans; oracle K = number of independent dataset parts present in the shared point sample; n_init=5, random_state=93, max_iter=300; same 4096 fit points',
            color_alignment='Hungarian maximum-overlap matching to GT, visualization only',
            gt_use='part count for diagnostic clustering, reference images, color matching, and metrics; no labels enter either network',
            metrics_scope='diagnostic on the prior 32 random objects; train/validation split is recorded, not a held-out benchmark',
            mesh_visualization='nearest shared sample point propagates predicted labels to original mesh face centers; GT face labels remain exact')
        write_json(output / 'protocol.json', protocol)
        records = []
        for row in selection['objects']:
            folder = output / 'objects' / row['key']
            folder.mkdir(parents=True, exist_ok=True)
            metadata_path = folder / 'metadata.json'
            if metadata_path.exists() and (folder / 'embeddings.npz').exists():
                record = json.loads(metadata_path.read_text())
                if record.get('status') == 'success':
                    records.append(record)
                    print('RESUME', row['key'], flush=True)
                    continue
            started = time.monotonic()
            print(f'COMPARE {row["index"]:02d}/32 {row["asset_id"]}', flush=True)
            record = dict(row)
            try:
                seed = 42 + row['index']
                np.random.seed(seed)
                torch.manual_seed(seed)
                assembly = CachedMotion(dataset / row['annotation']).load_mesh()
                vertices, faces = assembly['v'], assembly['f']
                face_parts = assembly['vp'][faces[:, 0]].astype(np.int32)
                motion_meta = json.loads((args.root_output / 'objects' / row['key'] / 'metadata.json').read_text())
                rotation = np.asarray(motion_meta['orientation']['rotation_to_z_up'])
                vertices = vertices @ rotation.T
                local, frame = normalize_mesh(vertices, bound=config.data.canonical_bound)
                points, point_faces = sample_surface(local, faces, 8192, np.random.default_rng(seed))
                encoder_points, _ = sample_surface(local, faces, 40000, np.random.default_rng(seed + 10000))
                gt_part_ids, gt = np.unique(face_parts[point_faces], return_inverse=True)
                gt = gt.astype(np.int32)
                fit_ids = np.random.default_rng(93).choice(len(points), 4096, replace=False)
                with torch.no_grad():
                    with autocast_context(torch.device('cuda'), config.train.precision):
                        result = v2({'points': torch.as_tensor(points, device='cuda')})
                    v2_embedding = result['part_embeddings'].float().cpu().numpy()
                    del result
                    pf_embedding = obtain_partfield_feats(
                        partfield, torch.as_tensor(encoder_points, device='cuda')[None],
                        torch.as_tensor(points, device='cuda')[None])[0].float().cpu().numpy()
                if not np.isfinite(v2_embedding).all() or not np.isfinite(pf_embedding).all():
                    raise ValueError('Nonfinite embedding')
                v2_cluster, v2_aligned, v2_metrics = cluster_embeddings(v2_embedding, gt, fit_ids)
                pf_cluster, pf_aligned, pf_metrics = cluster_embeddings(pf_embedding, gt, fit_ids)
                centers = np.asarray(local)[faces].mean(axis=1)
                nearest = cKDTree(points).query(centers, workers=8)[1].astype(np.int32)
                np.savez_compressed(folder / 'embeddings.npz', points=points,
                    point_face_indices=point_faces.astype(np.int32), gt_labels=gt,
                    gt_part_ids=gt_part_ids, fit_point_indices=fit_ids,
                    partfield_embeddings=pf_embedding, v2_embeddings=v2_embedding,
                    partfield_clusters=pf_cluster, v2_clusters=v2_cluster,
                    partfield_aligned=pf_aligned, v2_aligned=v2_aligned,
                    local_from_oriented_asset=np.asarray(frame['local_from_asset']),
                    oriented_asset_from_local=np.asarray(frame['asset_from_local']))
                np.savez_compressed(folder / 'mesh_labels.npz', vertices=local,
                    faces=faces.astype(np.int32), gt_face_parts=face_parts,
                    partfield_face_parts=gt_part_ids[pf_aligned[nearest]],
                    v2_face_parts=gt_part_ids[v2_aligned[nearest]],
                    nearest_query_point=nearest)
                split = 'validation' if asset_validation_split(row['asset_id'], config.data.validation_fraction,
                                                               config.data.split_seed) else 'train'
                record.update(status='success', v2_split=split, num_points=8192,
                    annotation_part_count=int(row['parts']), mesh_part_count=len(np.unique(face_parts)),
                    sampled_part_count=len(gt_part_ids), vertices=len(local), faces=len(faces),
                    partfield=pf_metrics, pointseg_v2=v2_metrics,
                    comparison_seconds=round(time.monotonic() - started, 3),
                    embeddings=f'objects/{row["key"]}/embeddings.npz',
                    mesh_labels=f'objects/{row["key"]}/mesh_labels.npz')
                print(f'  OK K={len(gt_part_ids)} ARI PartField={pf_metrics["ari"]:.3f} '
                      f'v2={v2_metrics["ari"]:.3f} {record["comparison_seconds"]}s', flush=True)
                del assembly, local, vertices, faces, centers, encoder_points, pf_embedding, v2_embedding
            except Exception as exc:
                record.update(status='error', error=str(exc), traceback=traceback.format_exc())
                print(record['traceback'], flush=True)
            write_json(metadata_path, record)
            records.append(record)
            write_json(output / 'inference_summary.json', records)
            gc.collect()
            torch.cuda.empty_cache()
        write_json(output / 'inference_summary.json', records)
    if args.stage in ('render', 'all'):
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).with_name('render_segmentation_comparison.py')),
                        '--output', str(output), '--workers', str(args.render_workers)], check=True)


if __name__ == '__main__':
    main()
