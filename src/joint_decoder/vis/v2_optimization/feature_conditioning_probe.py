#!/usr/bin/env python3
"""Tune-only diagnostic of per-object feature geometry, with no GT fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import cluster_embeddings, prototype_probe, summarize


def condition(z, method):
    z = np.asarray(z, dtype=np.float32)
    z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    if method == 'identity':
        return z
    z = z - z.mean(0, keepdims=True)
    if method.startswith('whiten'):
        power, shrink = {'whiten_quarter': (.25, .1),
                         'whiten_half': (.5, .1),
                         'whiten_half_strongreg': (.5, 1.)}[method]
        covariance = z.T @ z / len(z)
        values, vectors = np.linalg.eigh(covariance)
        scaling = np.maximum(values + shrink * values.mean(), 1e-8) ** -power
        z = (z @ vectors * scaling) @ vectors.T
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    methods = ['identity', 'center', 'whiten_quarter', 'whiten_half', 'whiten_half_strongreg']
    rows = {method: [] for method in methods}
    paths = sorted((args.evaluation / 'predictions').glob('*.npz'))
    with threadpool_limits(limits=1):
        for index, path in enumerate(paths):
            with np.load(path) as payload:
                z = payload['embeddings'].astype(np.float32)
                labels = payload['labels']
                fit_ids = payload['fit_ids']
                metadata = json.loads(str(payload['metadata'].item()))
            for method in methods:
                transformed = condition(z.copy(), method)
                _, _, metrics = cluster_embeddings(transformed, labels, fit_ids, seed=93, num_threads=1)
                probe, _, _ = prototype_probe(transformed, labels)
                rows[method].append(dict(**metadata, status='success', metrics=metrics,
                                         prototype_probe=probe))
            if (index + 1) % 16 == 0:
                print('objects', index + 1, flush=True)
    report = {'protocol': 'Per-object feature-only normalization; no GT fitting; fixed tune inputs and oracle K',
              'evaluation': str(args.evaluation),
              'methods': {name: {'summary': summarize(items), 'objects': items}
                          for name, items in rows.items()}}
    args.output.write_text(json.dumps(report, indent=2))
    for name, value in report['methods'].items():
        print(name, value['summary']['ari'], value['summary']['matched_part_miou'], flush=True)


if __name__ == '__main__':
    main()
