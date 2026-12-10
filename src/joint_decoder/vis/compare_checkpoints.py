#!/usr/bin/env python3
"""Fixed-point paired comparison against the saved step-7000 evaluation."""
import argparse
import collections
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from compare_segmentations import load_v2, cluster_embeddings
from run_unified import write_json
from multi_view_trellisv2_common.training_runtime import autocast_context

METRICS = ['ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou']


@torch.no_grad()
def predict(model, config, points, seed):
    torch.manual_seed(seed)
    with autocast_context(torch.device('cuda'), config.train.precision):
        result = model({'points': torch.as_tensor(points, device='cuda')})
    return result['part_embeddings'].float().cpu().numpy()


def paired_summary(records):
    result = {}
    for metric in METRICS:
        before = np.array([r['step7000'][metric] for r in records])
        after = np.array([r['step11000'][metric] for r in records])
        delta = after - before
        rng = np.random.default_rng(93)
        bootstrap = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        result[metric] = dict(step7000=float(before.mean()), step11000=float(after.mean()),
                             delta=float(delta.mean()), median_delta=float(np.median(delta)),
                             improved=int(np.sum(delta > 1e-8)), regressed=int(np.sum(delta < -1e-8)),
                             bootstrap_paired_mean_delta_95ci=np.percentile(bootstrap, [2.5, 97.5]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/segmentation_comparison'))
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_step7000_vs_11000'))
    parser.add_argument('--checkpoint', type=Path, default=Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00011000.pt'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline_report = json.loads((args.baseline / 'summary.json').read_text())
    source_protocol = json.loads((args.baseline / 'protocol.json').read_text())
    rows = baseline_report['samples']
    torch.set_num_threads(8)
    # Verify the old checkpoint reproduces saved features before attributing a
    # difference to training. The points and FPS start are exactly the old ones.
    print('Checking reproducibility of step 7000...', flush=True)
    old_model, old_config = load_v2(Path(source_protocol['checkpoint']), expected_step=7000)
    controls = []
    for index in [0, 19]:
        row = rows[index]
        with np.load(args.baseline / row['embeddings']) as data:
            actual = predict(old_model, old_config, data['points'], 42 + row['index'])
            error = float(np.max(np.abs(actual - data['v2_embeddings'])))
            assert np.allclose(actual, data['v2_embeddings'], atol=1e-5, rtol=1e-5), error
            controls.append(dict(key=row['key'], max_embedding_absolute_difference=error))
            print('  reproduced', row['key'], error, flush=True)
    del old_model
    gc.collect()
    torch.cuda.empty_cache()
    print('Loading step 11000...', flush=True)
    model, config = load_v2(args.checkpoint, expected_step=11000)
    assert config.data.num_points == 8192
    assert config.train.precision == old_config.train.precision
    protocol = dict(baseline=str(args.baseline), baseline_step=7000, checkpoint_step=11000,
                    checkpoint=str(args.checkpoint), checkpoint_bytes=args.checkpoint.stat().st_size,
                    checkpoint_mtime_ns=args.checkpoint.stat().st_mtime_ns,
                    source_protocol_sha256=hashlib.sha256((args.baseline / 'protocol.json').read_bytes()).hexdigest(),
                    objects=32, shared_query_points=8192, kmeans_fit_points=4096,
                    sampling='reuse saved XYZ, face correspondence, labels and fit indices byte-for-byte',
                    fps_seed='42 + object index, identical to baseline',
                    clustering='same cluster_embeddings function: L2-normalize, KMeans oracle-K, n_init=5, random_state=93, max_iter=300',
                    reproducibility_controls=controls,
                    caveat='26 train-split objects and 6 validation objects; diagnostic, not an independent benchmark')
    write_json(args.output / 'protocol.json', protocol)
    records = []
    for row in rows:
        started = time.monotonic()
        folder = args.output / 'objects' / row['key']
        folder.mkdir(parents=True, exist_ok=True)
        print(f'INFER {row["index"]:02d}/32 {row["category"]}', flush=True)
        with np.load(args.baseline / row['embeddings']) as data:
            embedding = predict(model, config, data['points'], 42 + row['index'])
            assert np.isfinite(embedding).all()
            labels, aligned, metrics = cluster_embeddings(embedding, data['gt_labels'], data['fit_point_indices'])
            np.savez_compressed(folder / 'prediction.npz',
                points=data['points'], gt_labels=data['gt_labels'], gt_part_ids=data['gt_part_ids'],
                point_face_indices=data['point_face_indices'], fit_point_indices=data['fit_point_indices'],
                embeddings=embedding, clusters=labels, aligned=aligned)
        record = {k: row[k] for k in ['index', 'key', 'asset_id', 'source_dataset', 'category',
                  'v2_split', 'sampled_part_count']}
        record.update(step7000=row['pointseg_v2'], step11000=metrics,
                      delta={m: metrics[m] - row['pointseg_v2'][m] for m in METRICS},
                      prediction=f'objects/{row["key"]}/prediction.npz',
                      seconds=round(time.monotonic() - started, 3))
        write_json(folder / 'metadata.json', record)
        records.append(record)
        write_json(args.output / 'inference_summary.json', records)
        print(f'  ARI {record["step7000"]["ari"]:.3f} -> {metrics["ari"]:.3f}; '
              f'mIoU {record["step7000"]["matched_part_miou"]:.3f} -> {metrics["matched_part_miou"]:.3f}', flush=True)
    report = dict(objects=32, overall=paired_summary(records),
                  by_split={split: paired_summary([r for r in records if r['v2_split'] == split])
                            for split in ['train', 'validation']},
                  by_source={source: paired_summary([r for r in records if r['source_dataset'] == source])
                             for source in sorted(set(r['source_dataset'] for r in records))},
                  baseline_partfield=baseline_report['mean_metrics']['partfield'], samples=records)
    write_json(args.output / 'summary.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ['samples', 'by_source']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
