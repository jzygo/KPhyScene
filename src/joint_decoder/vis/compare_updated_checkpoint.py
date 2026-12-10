#!/usr/bin/env python3
"""Compare a new normals-aware checkpoint with immutable historical predictions."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'v2_optimization'), '/home/jizy/project/phys_world/project/src']
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from evaluate import cluster_embeddings, prototype_probe, summarize, _part_metrics
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.config import load_config
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.model import PartAutoEncoder
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.sampling import surface_normals
from multi_view_trellisv2_common.training_runtime import autocast_context

METRICS = ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou')
METHODS = ('partfield', 'v2_7000', 'v2_11000', 'v2_contrast200', 'v2_updated6000')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str))
    tmp.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def saved_metrics(gt, raw, aligned, source_ids):
    k = len(np.unique(gt))
    overlap = np.bincount(gt * k + raw, minlength=k * k).reshape(k, k)
    rows, columns = linear_sum_assignment(-overlap)
    mapping = np.empty(k, dtype=np.int32)
    mapping[columns] = rows
    assert np.array_equal(aligned, mapping[raw])
    parts = _part_metrics(gt, aligned, k)
    sizes, predicted = np.bincount(gt, minlength=k), np.bincount(raw, minlength=k)
    ious = overlap / np.maximum(sizes[:, None] + predicted[None, :] - overlap, 1)
    for index, part in enumerate(parts):
        part['best_cluster_iou'] = float(ious[index].max())
        part['source_part_id'] = int(source_ids[index])
    small, tiny = [p for p in parts if p['fraction'] <= .01], [p for p in parts if p['count'] <= 64]
    mean = lambda values: float(np.mean(values)) if len(values) else None
    return dict(ari=float(adjusted_rand_score(gt, raw)), nmi=float(normalized_mutual_info_score(gt, raw)),
        matched_point_accuracy=float(np.mean(gt == aligned)), matched_part_miou=mean([p['iou'] for p in parts]),
        per_part=parts, per_part_iou=[p['iou'] for p in parts], k=k, actual_clusters=int(len(np.unique(raw))),
        small_part_count=len(small), small_part_miou=mean([p['iou'] for p in small]),
        small_part_recall=mean([p['recall'] for p in small]), tiny_part_count=len(tiny),
        tiny_part_miou=mean([p['iou'] for p in tiny]))


def paired(before, after):
    by_id = {row['asset_id']: row for row in before}
    result = {}
    for name in METRICS:
        a = np.array([by_id[row['asset_id']]['metrics'][name] for row in after])
        b = np.array([row['metrics'][name] for row in after])
        delta = b - a
        rng = np.random.default_rng(93)
        bootstrap = delta[rng.integers(len(delta), size=(20000, len(delta)))].mean(1)
        result[name] = dict(before=float(a.mean()), after=float(b.mean()), delta=float(delta.mean()),
            median_delta=float(np.median(delta)), ci95=np.quantile(bootstrap, [.025,.975]).tolist(),
            improved=int((delta > 1e-8).sum()), regressed=int((delta < -1e-8).sum()),
            tied=int((np.abs(delta) <= 1e-8).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00006000.pt'))
    parser.add_argument('--root', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate'))
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_updated6000_comparison'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    baseline = args.root / 'segmentation_comparison'
    old11000 = args.root / 'v2_step7000_vs_11000'
    old_summary = json.loads((baseline / 'summary.json').read_text())
    rows = old_summary['samples']
    assert len(rows) == 32
    contrast_report = json.loads((args.root / 'v2_optimization/diagnostic_candidate/diagnostic32/summary.json').read_text())
    contrast_rows = {row['asset_id']: row for row in contrast_report['objects']}
    stat = args.checkpoint.stat()
    signature = (stat.st_size, stat.st_mtime_ns)
    payload = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
    assert payload['contract'] == 'unified_vecset_part_embedding_v2' and payload['step'] == 6000
    assert 'normal_embed.2.weight' in payload['model'], 'This script expects the updated normals-aware architecture'
    config = load_config()
    for section, options in payload['config'].items():
        for key, value in options.items():
            setattr(getattr(config, section), key, value)
    config.validate()
    model = PartAutoEncoder(config.model, config.data.num_points).cuda().eval()
    model.load_state_dict(payload['model'], strict=True)
    model.gradient_checkpointing = False
    config_values = payload['config']
    del payload
    protocol = dict(checkpoint=str(args.checkpoint), checkpoint_step=6000,
        checkpoint_bytes=signature[0], checkpoint_mtime_ns=signature[1], config=config_values,
        architecture='updated XYZ + source-face normal encoder; 16D embeddings',
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), objects=32,
        sampling='exact original XYZ, point-face correspondences, GT labels, and 4096 fit indices',
        normals='current sampling.surface_normals on saved local-frame full mesh; no GT in network inputs',
        network_precision=config.train.precision, fps_seed='42 + original object index',
        clustering='L2; oracle GT K; KMeans n_init=5, seed=93, max_iter=300',
        historical_predictions='reuse saved raw clusters/alignment byte-for-byte; never load possibly replaced old checkpoint paths',
        historical_inputs={'PartField':'40000 encoder points + same8192 query points', 'old_v2':'8192 XYZ', 'new_v2':'same8192 XYZ + mesh face normals'},
        scope='32 historical diagnostic objects, 26 train / 6 validation by seed93 fraction.1; not heldout benchmark',
        source_summary_sha256=hashlib.sha256((baseline / 'summary.json').read_bytes()).hexdigest())
    write(args.output / 'protocol.json', protocol)
    records = {method: [] for method in METHODS}
    for row in rows:
        tick = time.monotonic()
        cached = load_arrays(baseline / row['embeddings'])
        mesh = load_arrays(baseline / row['mesh_labels'])
        points, gt = cached['points'], cached['gt_labels']
        assert points.shape == (8192,3)
        normals = surface_normals(mesh['vertices'], mesh['faces'], cached['point_face_indices'])
        assert np.allclose(np.linalg.norm(normals, axis=1), 1., atol=2e-6)
        # Source face IDs and independent mesh labels agree with the shared GT.
        assert np.array_equal(mesh['gt_face_parts'][cached['point_face_indices']], cached['gt_part_ids'][gt])
        torch.manual_seed(42 + row['index'])
        with torch.no_grad(), autocast_context(torch.device('cuda'), config.train.precision):
            result = model({'points': torch.as_tensor(points, device='cuda'),
                            'normals': torch.as_tensor(normals, device='cuda')})
        embedding = result['part_embeddings'].float().cpu().numpy()
        del result
        assert embedding.shape == (8192,16) and np.isfinite(embedding).all()
        raw, aligned, _ = cluster_embeddings(embedding, gt, cached['fit_point_indices'], seed=93)
        old = load_arrays(old11000 / 'objects' / row['key'] / 'prediction.npz')
        contrast = load_arrays(Path(contrast_rows[row['asset_id']]['prediction']))
        for other, label_key in [(old,'gt_labels'), (contrast,'labels')]:
            assert np.array_equal(points, other['points'])
            assert np.array_equal(gt, other[label_key])
        assert np.array_equal(cached['fit_point_indices'], old['fit_point_indices'])
        assert np.array_equal(cached['fit_point_indices'], contrast['fit_ids'])
        candidates = {
            'partfield': (cached['partfield_embeddings'],cached['partfield_clusters'],cached['partfield_aligned']),
            'v2_7000': (cached['v2_embeddings'],cached['v2_clusters'],cached['v2_aligned']),
            'v2_11000': (old['embeddings'],old['clusters'],old['aligned']),
            'v2_contrast200': (contrast['embeddings'],contrast['clusters'],contrast['aligned']),
            'v2_updated6000': (embedding,raw,aligned)}
        metadata = dict(asset_id=row['asset_id'], key=row['key'], source=row['source_dataset'],
            category=row['category'], split=row['v2_split'], v2_split=row['v2_split'], index=row['index'],
            fps_seed=42 + row['index'], mesh_labels=str(baseline / row['mesh_labels']))
        for method, (z, labels, colors) in candidates.items():
            directory = args.output / 'evaluations' / method
            prediction = directory / 'predictions' / (row['key'] + '.npz')
            prediction.parent.mkdir(parents=True, exist_ok=True)
            metrics = saved_metrics(gt, labels, colors, cached['gt_part_ids'])
            probe, probe_ids, probe_labels = prototype_probe(z, gt)
            np.savez_compressed(prediction, points=points, normals=normals, labels=gt,
                source_part_ids=cached['gt_part_ids'], point_face_indices=cached['point_face_indices'],
                fit_ids=cached['fit_point_indices'], embeddings=z.astype(np.float32), clusters=labels,
                aligned=colors, metadata=np.asarray(json.dumps(metadata)),
                probe_query_ids=probe_ids, probe_labels=probe_labels)
            record = dict(**metadata, status='success', metrics=metrics, prototype_probe=probe,
                prediction=str(prediction), point_count=len(points), embedding_dim=z.shape[1])
            records[method].append(record)
        print(f"INFER {row['index']:02d}/32 {row['asset_id']} ARI={records['v2_updated6000'][-1]['metrics']['ari']:.4f} mIoU={records['v2_updated6000'][-1]['metrics']['matched_part_miou']:.4f} {time.monotonic()-tick:.2f}s", flush=True)
    assert signature == (args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns), 'Checkpoint changed during inference'
    digest = hashlib.sha256()
    with args.checkpoint.open('rb') as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    assert signature == (args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns)
    protocol['checkpoint_sha256'] = digest.hexdigest()
    protocol['source_code_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(sys.modules[PartAutoEncoder.__module__].__file__), Path(sys.modules[surface_normals.__module__].__file__)]}
    write(args.output / 'protocol.json', protocol)
    reports = {}
    for method, items in records.items():
        report = dict(protocol={**protocol, 'method':method}, summary=summarize(items), objects=items,
            by_source={source:summarize([row for row in items if row['source']==source]) for source in sorted({r['source'] for r in items})},
            by_split={split:summarize([row for row in items if row['split']==split]) for split in ('train','validation')})
        write(args.output / 'evaluations' / method / 'summary.json', report)
        reports[method] = report
    summary = dict(protocol=protocol, methods={name:value['summary'] for name,value in reports.items()},
        paired_vs_new={name:paired(items, records['v2_updated6000']) for name,items in records.items() if name!='v2_updated6000'},
        by_split={split:{name:value['by_split'][split] for name,value in reports.items()} for split in ('train','validation')},
        by_source={source:{name:value['by_source'][source] for name,value in reports.items()} for source in reports['partfield']['by_source']})
    write(args.output / 'summary.json', summary)
    print(json.dumps(summary['methods'], indent=2), flush=True)


if __name__ == '__main__':
    main()
