#!/usr/bin/env python3
"""Parallel CPU clustering-seed audit of current v2 7000 versus 8000."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent / 'v2_optimization'))
import numpy as np
from threadpoolctl import threadpool_limits
from stability_check import (_load, _matched_inputs, _cluster, _statistics,
                             _side_summary, _bootstrap)
from analyze_comparison256 import DEFAULT_ROOT, write_json, append_stability

SEEDS = (0, 1, 2, 3, 4, 93)
METRICS = ('ari', 'matched_part_miou')


def one(job):
    item, root = job
    base_path = root / 'predictions/v2_7000' / (item['key'] + '.npz')
    new_path = root / 'predictions/v2_8000' / (item['key'] + '.npz')
    with threadpool_limits(limits=1):
        base, candidate = _load(base_path), _load(new_path)
        fit_ids, checks = _matched_inputs(base, candidate, 93)
        assert all(checks.values()), checks
        row = dict(index=item['index'], key=item['key'], asset_id=item['asset_id'],
                   source=item['source'], parts=int(len(np.unique(base['labels']))),
                   matched_inputs=True, saved_fit_ids_match_fixed_seed=checks)
        for side, data in (('baseline', base), ('candidate', candidate)):
            results = [_cluster(data['embeddings'], data['labels'], fit_ids, seed, 5) for seed in SEEDS]
            row[side] = dict(stored_embedding_dtype=data['stored_embedding_dtype'],
                            per_seed=results, summary=_side_summary(results))
        row['paired'] = {metric: _statistics([c[metric] - b[metric]
            for b, c in zip(row['baseline']['per_seed'], row['candidate']['per_seed'])])
            for metric in METRICS}
    return row


def summarize(rows):
    output = dict(objects=len(rows), baseline={}, candidate={}, paired={})
    for metric in METRICS:
        for side in ('baseline', 'candidate'):
            matrix = np.array([[r[metric] for r in row[side]['per_seed']] for row in rows])
            output[side][metric] = dict(object_macro_mean_over_seeds=float(matrix.mean()),
                object_macro_per_seed={str(seed): float(matrix[:, i].mean()) for i, seed in enumerate(SEEDS)},
                object_macro_seed_std=float(matrix.mean(0).std()),
                mean_within_object_seed_std=float(matrix.std(1).mean()))
        delta = np.array([row['paired'][metric]['mean'] for row in rows])
        output['paired'][metric] = _bootstrap(delta, 20000, 329)
        output['paired'][metric]['object_macro_delta_per_seed'] = {
            str(seed): float(np.mean([row['candidate']['per_seed'][i][metric] -
                                     row['baseline']['per_seed'][i][metric] for row in rows]))
            for i, seed in enumerate(SEEDS)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    items = json.loads((args.root / 'inputs_manifest.json').read_text())['items']
    started = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for row in pool.map(one, [(item, args.root) for item in items], chunksize=1):
            rows.append(row)
            if len(rows) % 32 == 0:
                print('STABILITY', len(rows), '/', len(items), flush=True)
    assert len(rows) == 256
    groups = {'source': {}, 'part_count': {}}
    for source in sorted({r['source'] for r in rows}):
        groups['source'][source] = summarize([r for r in rows if r['source'] == source])
    for label, lo, hi in [('<=8', 0, 8), ('9-16', 9, 16), ('>16', 17, float('inf'))]:
        group = [r for r in rows if lo <= r['parts'] <= hi]
        if group:
            groups['part_count'][label] = summarize(group)
    report = dict(protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        baseline='v2_7000', candidate='v2_8000', network_inference=False,
        cluster_seeds=list(SEEDS), kmeans_n_init=5, fit_seed=93, fixed_fit_points=4096,
        oracle_k=True, embeddings='BF16 network inference, saved FP32, CPU L2-normalized clustering',
        workers=args.workers, blas_threads_per_worker=1, bootstrap_iterations=20000,
        bootstrap_unit='object, after averaging its paired deltas across clustering seeds',
        primary_seed93_predictions_unchanged=True), summary=summarize(rows), groups=groups,
        objects=rows, seconds=time.monotonic()-started)
    write_json(args.root / 'stability_7000_vs_8000.json', report)
    append_stability(args.root)
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
