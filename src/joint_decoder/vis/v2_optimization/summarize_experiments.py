#!/usr/bin/env python3
"""Paired Round-1 tune-only analysis; never opens the confirm split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('/data/jizy/phys_world_outputs/particulate/v2_optimization')
ARMS = ('baseline', 'skip', 'local', 'contrast')
METRICS = ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou',
           'prototype_probe_ari', 'prototype_probe_accuracy', 'prototype_probe_part_miou',
           'part_macro_miou', 'small_part_miou', 'small_part_recall', 'tiny_part_miou')


def components(row, metric):
    """Sum/count representation allows object-clustered bootstrap of part means."""
    if metric.startswith('prototype_probe_'):
        value = row['prototype_probe'][metric.removeprefix('prototype_probe_')]
        return (float(value), 1) if value is not None else (0., 0)
    if metric in ('part_macro_miou', 'small_part_miou', 'small_part_recall', 'tiny_part_miou'):
        parts = row['metrics']['per_part']
        if metric.startswith('small_'):
            parts = [part for part in parts if part['fraction'] <= .01]
        elif metric.startswith('tiny_'):
            parts = [part for part in parts if part['count'] <= 64]
        key = 'recall' if metric.endswith('recall') else 'iou'
        return sum(part[key] for part in parts), len(parts)
    return float(row['metrics'][metric]), 1


def describe(row):
    fractions = [part['fraction'] for part in row['metrics']['per_part']]
    return dict(asset_id=row['asset_id'], source=row['source'], key=row['key'],
                moving=row.get('moving'), k=row['metrics']['k'],
                largest_gt_part_fraction=max(fractions),
                small_parts=sum(fraction <= .01 for fraction in fractions),
                gt_part_entropy=float(-np.dot(fractions, np.log(np.maximum(fractions, 1e-15)))))


def _ratio(values):
    return float(values[:, 0].sum() / values[:, 1].sum()) if values[:, 1].sum() else None


def paired_stats(reference, candidate, ids, *, repetitions=20000, seed=20261026):
    if not ids:
        return dict(objects=0, metrics={})
    statistics = {}
    rng = np.random.default_rng(seed)
    # Exactly the same sampled object indices are used for every metric.
    indices = rng.integers(0, len(ids), size=(repetitions, len(ids)))
    for metric in METRICS:
        before = np.asarray([components(reference[asset], metric) for asset in ids], float)
        after = np.asarray([components(candidate[asset], metric) for asset in ids], float)
        if not np.array_equal(before[:, 1], after[:, 1]):
            raise ValueError(f'GT counts differ for {metric}')
        valid = before[:, 1] > 0
        if not valid.any():
            statistics[metric] = None
            continue
        before_mean, after_mean = _ratio(before), _ratio(after)
        numerator = (after[:, 0] - before[:, 0])[indices].sum(1)
        denominator = before[:, 1][indices].sum(1)
        bootstrap = numerator[denominator > 0] / denominator[denominator > 0]
        delta = (after[valid, 0] - before[valid, 0]) / before[valid, 1]
        ci = np.quantile(bootstrap, [.025, .975]).tolist()
        statistics[metric] = dict(reference=before_mean, candidate=after_mean,
                                  delta=after_mean - before_mean, ci95=ci,
                                  ci_excludes_zero=bool(ci[0] > 0 or ci[1] < 0),
                                  bootstrap_fraction_delta_gt_zero=float(np.mean(bootstrap > 0)),
                                  objects_with_metric=int(valid.sum()),
                                  wins=int((delta > 1e-9).sum()),
                                  ties=int((np.abs(delta) <= 1e-9).sum()),
                                  losses=int((delta < -1e-9).sum()),
                                  wins_at_least_001=int((delta >= .01).sum()),
                                  losses_at_least_001=int((delta <= -.01).sum()),
                                  median_object_delta=float(np.median(delta)))
    return dict(objects=len(ids), metrics=statistics)


def _k_bin(value):
    return '02-03' if value <= 3 else '04-07' if value <= 7 else '08-15' if value <= 15 else '16+'


def _area_bin(value):
    return '<=0.50' if value <= .5 else '(0.50,0.80]' if value <= .8 else '(0.80,0.95]' if value <= .95 else '>0.95'


def comparison(reference, candidate, ids, *, repetitions=20000, seed=20261026):
    result = paired_stats(reference, candidate, ids, repetitions=repetitions, seed=seed)
    descriptions = {asset: describe(reference[asset]) for asset in ids}
    groupers = dict(by_source=lambda row: row['source'],
                    by_gt_k=lambda row: _k_bin(row['k']),
                    by_largest_gt_part_fraction=lambda row: _area_bin(row['largest_gt_part_fraction']),
                    by_motion=lambda row: 'moving' if row['moving'] else 'static')
    for group_name, grouper in groupers.items():
        labels = sorted({grouper(row) for row in descriptions.values()})
        result[group_name] = {label: paired_stats(reference, candidate,
            [asset for asset in ids if grouper(descriptions[asset]) == label],
            repetitions=repetitions, seed=seed) for label in labels}
    per_object = []
    for asset in ids:
        row = descriptions[asset].copy()
        row['metrics'] = {}
        for metric in METRICS:
            before, before_count = components(reference[asset], metric)
            after, after_count = components(candidate[asset], metric)
            row['metrics'][metric] = (dict(reference=before / before_count,
                candidate=after / after_count, delta=(after - before) / before_count)
                if before_count else None)
        per_object.append(row)
    result['per_object'] = per_object
    for metric in ('ari', 'matched_part_miou', 'prototype_probe_ari'):
        ranked = sorted(per_object, key=lambda row: row['metrics'][metric]['delta'])
        result['worst_' + metric] = ranked[:10]
        result['best_' + metric] = ranked[-10:][::-1]
    return result


def summarize(root=ROOT, *, repetitions=20000, seed=20261026):
    root = Path(root)
    runs, inputs = {}, []
    # This explicit allow-list deliberately excludes data/manifest.json and
    # every confirm path, even if future experiment outputs add such folders.
    for arm in ARMS:
        for step in ([0, 200, 400] if arm == 'baseline' else [200, 400]):
            label = f'{arm}_{step:04d}'
            path = root / f'r1_{arm}' / f'eval_{step:04d}' / 'summary.json'
            payload = json.loads(path.read_text())
            rows = payload['objects']
            if len(rows) != 64 or any(row.get('status') != 'success' for row in rows):
                raise ValueError(f'expected 64 successful tune evaluations: {path}')
            if any(row.get('split') != 'validation' for row in rows):
                raise ValueError(f'non-validation row in tune evaluation: {path}')
            runs[label] = dict(summary=payload['summary'], by_source=payload['by_source'],
                               rows={row['asset_id']: row for row in rows})
            inputs.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    ids = sorted(runs['baseline_0000']['rows'])
    for label, run in runs.items():
        if set(run['rows']) != set(ids):
            raise ValueError(f'objects differ in {label}')
        for asset in ids:
            if ([row['count'] for row in run['rows'][asset]['metrics']['per_part']] !=
                    [row['count'] for row in runs['baseline_0000']['rows'][asset]['metrics']['per_part']]):
                raise ValueError(f'GT part counts differ in {label}: {asset}')
    comparisons = {}
    def add(reference, candidate):
        name = candidate + '_vs_' + reference
        comparisons[name] = comparison(runs[reference]['rows'], runs[candidate]['rows'], ids,
                                       repetitions=repetitions, seed=seed)
    for arm in ARMS:
        for step in [200, 400]:
            add('baseline_0000', f'{arm}_{step:04d}')
        add(f'{arm}_0200', f'{arm}_0400')
        if arm != 'baseline':
            for step in [200, 400]:
                add(f'baseline_{step:04d}', f'{arm}_{step:04d}')
    instability_cases = {}
    for name in ('baseline_0400_vs_baseline_0000',
                 'contrast_0200_vs_baseline_0000',
                 'contrast_0400_vs_contrast_0200'):
        instability_cases[name] = [row for row in comparisons[name]['per_object']
            if row['metrics']['ari']['delta'] <= -.15
            and abs(row['metrics']['prototype_probe_ari']['delta']) <= .03]
    findings = [
        dict(claim='Continuing the original loss for400steps hurts this tune set.',
             evidence='baseline_0400_vs_baseline_0000',
             interpretation='Both ARI and object mIoU paired95% intervals exclude zero on the negative side. This does not alone identify overfitting, backbone drift, or data/augmentation mismatch.'),
        dict(claim='The relative loss is better than the original loss at equal training steps, but has not established an improvement over the starting checkpoint.',
             evidence=['contrast_0200_vs_baseline_0200', 'contrast_0400_vs_baseline_0400',
                       'contrast_0200_vs_baseline_0000'],
             interpretation='At200steps ARI gains against the start, while mIoU is nearly unchanged and both improvement intervals include zero. At400steps absolute performance falls again.'),
        dict(claim='The skip/local additions have no convincing benefit under this short schedule.',
             evidence=['skip_0400_vs_baseline_0400', 'local_0400_vs_baseline_0400'],
             interpretation='Small equal-step differences have intervals crossing zero. This is not proof that these architecture ideas can never help.'),
        dict(claim='Catastrophic cluster changes can occur while the GT prototype probe barely changes.',
             evidence='cluster_instability_cases',
             interpretation='This suggests sensitivity of the embedding partition to cluster allocation, beyond a simple loss of GT-separable information. The GT probe remains diagnostic, not a deployable score.'),
        dict(claim='The new loss improves pooled small-part recall, without establishing small-part IoU improvement.',
             evidence='contrast_0200_vs_baseline_0000',
             interpretation='150small parts occur in29objects; use object-clustered confidence intervals rather than pretending150parts are independent.'),
    ]
    recommendations = [
        dict(priority=1, test='Isolate representation drift before adding another architecture.',
             design='From the same starting checkpoint compare the relative loss with a frozen pretrained body/part-head-only update against a smaller full-model learning rate. Evaluate at50/100/200steps.',
             decision='Require both object mIoU and ARI gains against the original checkpoint; retain the unchanged starting model as a candidate. Do not select only by lower train loss or ARI.'),
        dict(priority=2, test='Trace fixed-feature clustering failures on the catastrophic regression objects.',
             design='Keep the existing FPS and fit points; compare assignments, GT support/query probe, per-part recall/precision, feature anisotropy and cluster centroid sizes. If testing a clustering correction, choose its fixed rule on tune only.',
             focus_assets=['hy3d--23a67fecb3ff4592a3b5d9d6b7344b10', 'physxnet--4919',
                           'cached--home-others-lamp-1920618e055671f664d506e4bd4cf560'],
             decision='A stable GT probe with a collapsed KMeans partition warrants an embedding/decoder geometry diagnosis rather than adding many auxiliary losses.'),
        dict(priority=3, test='Protect the weak subgroups and distinguish recall from clean separation.',
             design='Track K2-3 and K4-7 objects, hy3d/physxnet sources, and small-part IoU together with recall. The >.8largest-part groups contain only one object each and cannot support broad claims.',
             decision='Inspect the same per-object regression cases at every checkpoint and reject a mean gain driven by a few compensating improvements.'),
        dict(priority=4, test='Keep final confirmation sealed while iterating.',
             design='Use the64tune objects for the next controlled comparison; after fixing a single candidate, compare it once against the unchanged starting checkpoint on the64confirm objects.',
             decision='The current report never opens confirm data or confirm model outputs.'),
    ]
    output = dict(protocol=dict(scope='64 fixed tune objects only; confirm never opened',
                    bootstrap='paired resampling of objects with replacement; GT parts remain within each object',
                    repetitions=repetitions, seed=seed, confidence=.95,
                    multiplicity='exploratory intervals, not corrected for multiple comparisons',
                    small_parts='<=1% of sampled points', tiny_parts='<=64 points',
                    part_macro='all GT parts equally weighted; bootstrap resamples complete objects',
                    gt_k_bins=['02-03', '04-07', '08-15', '16+'],
                    largest_part_fraction_bins=['<=0.50', '(0.50,0.80]', '(0.80,0.95]', '>0.95']),
                  inputs=inputs,
                  runs={name: {key: value for key, value in run.items() if key != 'rows'} for name, run in runs.items()},
                  comparisons=comparisons, findings=findings,
                  cluster_instability_cases=instability_cases,
                  round2_recommendations=recommendations)
    destination = root / 'round1_analysis.json'
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    for name, row in comparisons.items():
        a, m = row['metrics']['ari'], row['metrics']['matched_part_miou']
        print(f'{name}: ARI {a["delta"]:+.5f} {a["ci95"]} W/L={a["wins"]}/{a["losses"]}; '
              f'mIoU {m["delta"]:+.5f} {m["ci95"]} W/L={m["wins"]}/{m["losses"]}')
    print('WROTE', destination)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bootstrap-repetitions', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261026)
    arguments = parser.parse_args()
    summarize(arguments.root, repetitions=arguments.bootstrap_repetitions, seed=arguments.seed)
