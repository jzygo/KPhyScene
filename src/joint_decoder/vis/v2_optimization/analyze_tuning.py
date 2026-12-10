#!/usr/bin/env python3
"""Refresh tune-only R1-R6 comparisons and figures without opening confirm.

Reuses the earlier paired-statistics implementation instead of repeating the
Round1 case gallery. Only completed eval_NNNN/summary.json in r[1-6]_* runs,
their run_config/training_log files, and the explicitly allowed feature-only
conditioning diagnostic are read. No checkpoint/model inference is performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from summarize_experiments import components, paired_stats, METRICS

ROOT = Path('/data/jizy/phys_world_outputs/particulate/v2_optimization')
MAIN = ('ari', 'matched_part_miou', 'part_macro_miou', 'small_part_miou',
        'small_part_recall', 'prototype_probe_ari')


def _write_csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with Path(path).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _k_group(k):
    return '<=8' if k <= 8 else '9-16' if k <= 16 else '>16'


def _configuration(run, *, seed=True, loss=True, variant=True):
    args = run['config']['arguments']
    result = dict(base_checkpoint=args['base_checkpoint'],
                  data_manifest_sha256=run['config']['data_manifest_sha256'],
                  batch_size=args['batch_size'], lr=args['lr'],
                  train_mode=args.get('train_mode', 'head'),
                  unfreeze_last=args.get('unfreeze_last', 0),
                  no_rotation=args.get('no_rotation', False))
    if result['train_mode'] == 'all' or result['unfreeze_last']:
        result['backbone_lr'] = args['backbone_lr']
    if seed:
        result['seed'] = args['seed']
    if variant:
        result['variant'] = args['variant']
    if loss:
        result['loss'] = args['loss']
        if args['loss'] in ('contrast', 'prototype'):
            result['temperature'] = args['temperature']
            result['contrast_scale'] = args.get('contrast_scale', 1.)
        if args['loss'] == 'hinge':
            result['hinge_margin'] = args.get('hinge_margin', .2)
    return result


def _derived_summary(rows):
    result = {}
    for metric in METRICS:
        pairs = np.asarray([components(row, metric) for row in rows.values()], dtype=float)
        result[metric] = float(pairs[:, 0].sum() / pairs[:, 1].sum()) if pairs[:, 1].sum() else None
    parts = [part for row in rows.values() for part in row['metrics']['per_part']]
    small = [part for part in parts if part['fraction'] <= .01]
    tiny = [part for part in parts if part['count'] <= 64]
    result.update(objects=len(rows), part_count=len(parts), small_part_count=len(small),
                  tiny_part_count=len(tiny),
                  small_part_precision=_mean(part['precision'] for part in small),
                  small_part_objects=sum(any(part['fraction'] <= .01 for part in row['metrics']['per_part'])
                                         for row in rows.values()),
                  tiny_part_objects=sum(any(part['count'] <= 64 for part in row['metrics']['per_part'])
                                        for row in rows.values()))
    return result


def _training(run):
    path = run['path'] / 'training_log.jsonl'
    logs = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The last line can be in flight during an R6 refresh.
            if 'step' in row and 'assets' in row:
                logs.append(row)
    logs.sort(key=lambda row: row['step'])
    assets, draws, result = set(), 0, []
    for row in logs:
        assets.update(row['assets'])
        draws += len(row['assets'])
        result.append(dict(step=row['step'], draws=draws, unique_assets=len(assets),
                           loss=row.get('loss'), grad_norm=row.get('grad_norm'),
                           same_cosine=row.get('same_cosine'), different_cosine=row.get('different_cosine'),
                           step_seconds=row.get('step_seconds')))
    return result


def _audit(run, checkpoint, initial_ids):
    rows = checkpoint['rows']
    if set(rows) != set(initial_ids) or len(rows) != 64:
        raise ValueError(f'{checkpoint["name"]}: expected exactly the fixed64tune asset IDs')
    if any(row.get('status') != 'success' or row.get('split') != 'validation' for row in rows.values()):
        raise ValueError(f'{checkpoint["name"]}: unsuccessful/non-validation rows')
    derived = _derived_summary(rows)
    differences = {}
    for metric in METRICS:
        a, b = derived[metric], checkpoint['summary'].get(metric)
        if a is None or b is None:
            if a is not b:
                raise ValueError(f'{checkpoint["name"]}: inconsistent missing {metric}')
        else:
            differences[metric] = abs(a - b)
            if abs(a - b) > 1e-10:
                raise ValueError(f'{checkpoint["name"]}: summary aggregation mismatch for {metric}')
    checkpoint['derived'] = derived
    return max(differences.values(), default=0.)


def load(root):
    initial_path = root / 'r1_baseline/eval_0000/summary.json'
    initial_payload = json.loads(initial_path.read_text())
    initial_ids = sorted(row['asset_id'] for row in initial_payload['objects'])
    runs, checkpoints, inputs = {}, {}, []
    audit_max = 0.
    for path in sorted(root.glob('r[1-6]_*')):
        config_path = path / 'run_config.json'
        if not path.is_dir() or not config_path.exists():
            continue
        config = json.loads(config_path.read_text())
        run = dict(path=path, name=path.name, round=int(path.name[1]), config=config, checkpoints=[])
        run['training'] = _training(run)
        for report_path in sorted(path.glob('eval_[0-9][0-9][0-9][0-9]/summary.json')):
            try:
                raw = report_path.read_bytes()
                payload = json.loads(raw)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            step = int(report_path.parent.name.removeprefix('eval_'))
            name = path.name + f'@{step:04d}'
            checkpoint = dict(name=name, run=path.name, step=step, path=str(report_path),
                              summary=payload['summary'],
                              rows={row['asset_id']: row for row in payload['objects']})
            audit_max = max(audit_max, _audit(run, checkpoint, initial_ids))
            for asset in initial_ids:
                initial = next(row for row in initial_payload['objects'] if row['asset_id'] == asset)
                if ([part['count'] for part in checkpoint['rows'][asset]['metrics']['per_part']] !=
                        [part['count'] for part in initial['metrics']['per_part']]):
                    raise ValueError(f'GT sample changed:{name}/{asset}')
            checkpoints[name] = checkpoint
            run['checkpoints'].append(name)
            inputs.append(dict(path=str(report_path), sha256=hashlib.sha256(raw).hexdigest()))
        run['complete'] = bool(run['checkpoints']) and max(checkpoints[key]['step'] for key in run['checkpoints']) >= config['arguments']['steps']
        runs[path.name] = run
    return runs, checkpoints, initial_ids, inputs, audit_max


def _matching_controls(run, runs, *, original_loss=True):
    if (original_loss and run['config']['arguments']['loss'] == 'baseline'
            and run['config']['arguments']['variant'] == 'baseline'):
        return []  # This arm is itself the original-loss continuation control.
    matches = []
    for name, other in runs.items():
        if name == run['name']:
            continue
        if original_loss:
            if other['config']['arguments']['loss'] != 'baseline':
                continue
            if _configuration(run, loss=False, variant=False) != _configuration(other, loss=False, variant=False):
                continue
            same_variant = run['config']['arguments']['variant'] == other['config']['arguments']['variant']
            matches.append((not same_variant, abs(run['round'] - other['round']), name))
        else:
            if other['config']['arguments']['variant'] != 'baseline':
                continue
            if _configuration(run, variant=False) != _configuration(other, variant=False):
                continue
            matches.append((False, abs(run['round'] - other['round']), name))
    return [name for _, _, name in sorted(matches)]


def _flatten_comparison(kind, reference, candidate, stats, group='all'):
    return [dict(kind=kind, reference_checkpoint=reference, candidate_checkpoint=candidate, group=group, metric=metric,
                 **value) for metric, value in stats['metrics'].items() if value is not None]


def _rolling(values, window=25):
    values = np.asarray(values, float)
    return np.convolve(values, np.ones(window) / window, 'valid') if len(values) >= window else values


def figures(root, runs, checkpoints, initial, comparisons, seed_groups, capacity=None):
    plotdir = root / 'tuning_figures'
    plotdir.mkdir(exist_ok=True)
    rounds = sorted({run['round'] for run in runs.values() if run['checkpoints']})
    colors = plt.get_cmap('tab10').colors
    fig, axes = plt.subplots(len(rounds), 2, figsize=(14, 3.15 * len(rounds)), squeeze=False)
    for i, round_number in enumerate(rounds):
        group = [run for run in runs.values() if run['round'] == round_number and run['checkpoints']]
        for j, metric in enumerate(('ari', 'matched_part_miou')):
            axis = axes[i, j]
            axis.axhline(initial['summary'][metric], color='#222222', ls=':', lw=1.3, label='Original 11000')
            for index, run in enumerate(group):
                rows = [checkpoints[key] for key in run['checkpoints']]
                axis.plot([row['step'] for row in rows], [row['summary'][metric] for row in rows],
                          marker='o', ms=4, lw=1.4, color=colors[index],
                          label=run['name'].split('_', 1)[1])
            axis.set_title(f'R{round_number} — {"ARI" if metric == "ari" else "Object-macro mIoU"}')
            axis.set_xlabel('Additional optimizer steps from 11000')
            axis.set_ylabel('Fixed tune set (64 objects)')
            axis.grid(alpha=.2)
            axis.legend(fontsize=7.5, ncol=2, loc='best')
    fig.suptitle('Tune learning curves — each arm starts from the same checkpoint at step 11000', y=1.002)
    fig.tight_layout()
    fig.savefig(plotdir / 'learning_curves.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(len(rounds), 2, figsize=(14, 3.0 * len(rounds)), squeeze=False)
    for i, round_number in enumerate(rounds):
        group = [run for run in runs.values() if run['round'] == round_number and run['checkpoints']]
        for j, metric in enumerate(('small_part_miou', 'prototype_probe_ari')):
            axis = axes[i, j]
            axis.axhline(initial['summary'][metric], color='#222222', ls=':', label='Original 11000')
            for index, run in enumerate(group):
                values = [checkpoints[key] for key in run['checkpoints']]
                axis.plot([row['step'] for row in values], [row['summary'][metric] for row in values],
                          marker='o', ms=3, color=colors[index], label=run['name'].split('_', 1)[1])
            axis.set_title(f'R{round_number} — ' + ('Pooled small-part mIoU' if j == 0 else 'GT prototype probe ARI (diagnostic)'))
            axis.set_xlabel('Additional optimizer steps')
            axis.grid(alpha=.2)
            axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(plotdir / 'small_parts_and_gt_probe_curves.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    capacity_examples = [('width_only', 'r4_wide_baseline@0200'),
                         ('width_only', 'r4_wide_contrast@0200'),
                         ('matched_original_loss', 'r2_contrast_low@0200'),
                         ('width_only', 'r6_full_wide_contrast@0200')]
    selected = [next((row for row in (capacity or []) if row['kind'] == kind and row['candidate'] == name), None)
                for kind, name in capacity_examples]
    if any(row is not None for row in selected):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for axis, row in zip(axes.flat, selected):
            if row is None:
                axis.axis('off')
                continue
            for metric_index, metric in enumerate(('ari', 'matched_part_miou')):
                for index, group in enumerate(('<=8', '9-16', '>16')):
                    stats = row['by_gt_k'][group]['metrics'][metric]
                    delta, (low, high) = stats['delta'], stats['ci95']
                    axis.errorbar(index + (metric_index - .5) * .16, delta,
                                  yerr=[[max(0, delta-low)], [max(0, high-delta)]],
                                  fmt='o', color=colors[metric_index], capsize=3,
                                  label=('ARI' if metric_index == 0 else 'Object mIoU') if index == 0 else None)
            axis.set_xticks(range(3), [f'K {group}\n(n={row["by_gt_k"][group]["objects"]})'
                                      for group in ('<=8', '9-16', '>16')])
            axis.axhline(0, color='black', lw=1)
            axis.set_ylabel('Paired score difference')
            axis.set_title(row['candidate'] + '\nvs ' + row['reference'], fontsize=10)
            axis.legend(fontsize=8)
            axis.grid(alpha=.2)
        fig.suptitle('Capacity diagnostic: width and relative loss by GT part count (tune only)')
        fig.tight_layout()
        fig.savefig(plotdir / 'capacity_by_gt_parts.png', dpi=170, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(len(rounds), 2, figsize=(14, 2.8 * len(rounds)), squeeze=False)
    for i, round_number in enumerate(rounds):
        for index, run in enumerate(run for run in runs.values() if run['round'] == round_number and run['training']):
            logs = run['training']
            label = run['name'].split('_', 1)[1]
            axes[i, 0].plot([row['draws'] for row in logs], [row['unique_assets'] for row in logs],
                            color=colors[index], label=label)
            norms = _rolling([row['grad_norm'] for row in logs])
            xs = [row['step'] for row in logs][-len(norms):]
            axes[i, 1].plot(xs, norms, color=colors[index], label=label)
        axes[i, 0].set_title(f'R{round_number} — actual training coverage')
        axes[i, 0].set_xlabel('Cumulative object draws')
        axes[i, 0].set_ylabel('Unique assets seen')
        axes[i, 1].set_title(f'R{round_number} — gradient norm, 25-step moving mean')
        axes[i, 1].set_xlabel('Optimizer steps')
        axes[i, 1].set_ylabel('Trainable-parameter grad norm')
        for axis in axes[i]:
            axis.grid(alpha=.2)
            axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(plotdir / 'coverage_and_gradients.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    best = [max([checkpoints[key] for key in run['checkpoints'] if checkpoints[key]['step'] > 0],
                key=lambda row: row['summary']['matched_part_miou']) for run in runs.values()
            if any(checkpoints[key]['step'] > 0 for key in run['checkpoints'])]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, len(best) * .35)), sharey=True)
    names = [row['name'] for row in best]
    for j, metric in enumerate(('ari', 'matched_part_miou')):
        axis = axes[j]
        for index, row in enumerate(best):
            stats = comparisons[row['name']]['vs_initial']['metrics'][metric]
            delta, (low, high) = stats['delta'], stats['ci95']
            axis.errorbar(delta, index, xerr=[[max(0, delta - low)], [max(0, high - delta)]],
                          fmt='o', ms=4, color=colors[runs[row['run']]['round'] - 1], capsize=2)
        axis.axvline(0, color='black', lw=1)
        axis.set_xlabel('Δ ARI' if metric == 'ari' else 'Δ object-macro mIoU')
        axis.grid(alpha=.2)
        axis.set_title('Tune-selected best mIoU checkpoint per run')
    axes[0].set_yticks(range(len(best)), names, fontsize=7.5)
    axes[0].invert_yaxis()
    fig.suptitle('Against original 11000 — paired object bootstrap 95% CI; checkpoint selection is optimistic')
    fig.tight_layout()
    fig.savefig(plotdir / 'selected_checkpoint_deltas.png', dpi=170, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plotted = False
    for group in seed_groups:
        if max([row['seeds'] for row in group['steps']], default=0) < 2:
            continue
        for i, metric in enumerate(('ari', 'matched_part_miou')):
            for run_name in group['runs']:
                run = runs[run_name]
                rows = [checkpoints[key] for key in run['checkpoints']]
                axes[i].plot([row['step'] for row in rows], [row['summary'][metric] for row in rows],
                             marker='o', label=f'seed{run["config"]["arguments"]["seed"]}')
            axes[i].axhline(initial['summary'][metric], color='black', ls=':', label='Original 11000')
            axes[i].set_xlabel('Optimizer steps')
            axes[i].set_ylabel('ARI' if metric == 'ari' else 'Object-macro mIoU')
            axes[i].grid(alpha=.2)
            axes[i].legend(fontsize=8)
        plotted = True
    if plotted:
        fig.suptitle('Matched training configurations, different training seeds')
        fig.tight_layout()
        fig.savefig(plotdir / 'training_seed_variability.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    names = ('learning_curves.png', 'small_parts_and_gt_probe_curves.png', 'capacity_by_gt_parts.png',
             'coverage_and_gradients.png', 'selected_checkpoint_deltas.png', 'training_seed_variability.png')
    return [str((plotdir / name).relative_to(root)) for name in names if (plotdir / name).exists()]


def analyze(root=ROOT, *, repetitions=20000, seed=20261026):
    root = Path(root)
    runs, checkpoints, ids, inputs, audit_max = load(root)
    initial = checkpoints['r1_baseline@0000']
    initial_rows = initial['rows']
    buckets = {group: [asset for asset in ids if _k_group(initial_rows[asset]['metrics']['k']) == group]
               for group in ('<=8', '9-16', '>16')}
    comparison_cache, capacity_cache = {}, {}
    previous_path = root / 'tuning_analysis.json'
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        old_inputs = {row['path']: row['sha256'] for row in previous['inputs']}
        new_inputs = {row['path']: row['sha256'] for row in inputs}
        valid = {name for name, row in checkpoints.items()
                 if old_inputs.get(row['path']) == new_inputs.get(row['path'])}
        if (previous.get('bootstrap_repetitions') == repetitions
                and previous.get('bootstrap_seed') == seed):
            for name, row in previous['comparisons'].items():
                if name in valid and previous['initial_reference'] in valid:
                    comparison_cache[previous['initial_reference'], name] = row['vs_initial']
                control = row.get('matched_original_loss_control')
                if control and name in valid and control['reference'] in valid:
                    comparison_cache[control['reference'], name] = control['statistics']
            for row in previous['capacity_comparisons']:
                if row['reference'] in valid and row['candidate'] in valid:
                    capacity_cache[row['reference'], row['candidate']] = row['by_gt_k']
    def paired(reference, candidate):
        cache_key = reference['name'], candidate['name']
        if cache_key not in comparison_cache:
            comparison_cache[cache_key] = paired_stats(reference['rows'], candidate['rows'], ids,
                                                       repetitions=repetitions, seed=seed)
        return comparison_cache[cache_key]
    comparisons, csv_comparisons, csv_checkpoints, csv_objects, csv_sources, capacity = {}, [], [], [], [], []
    for name, checkpoint in checkpoints.items():
        run = runs[checkpoint['run']]
        args = run['config']['arguments']
        record = dict(vs_initial=paired(initial, checkpoint))
        csv_comparisons += _flatten_comparison('vs_initial', initial['name'], name, record['vs_initial'])
        controls = _matching_controls(run, runs)
        chosen = None
        for other_name in controls:
            possible = f'{other_name}@{checkpoint["step"]:04d}'
            if possible in checkpoints:
                chosen = checkpoints[possible]
                break
        if chosen is not None:
            same_variant = args['variant'] == runs[chosen['run']]['config']['arguments']['variant']
            record['matched_original_loss_control'] = dict(reference=chosen['name'],
                scope='loss_only' if same_variant else 'architecture_plus_loss_or_architecture',
                statistics=paired(chosen, checkpoint))
            csv_comparisons += _flatten_comparison('matched_original_loss', chosen['name'], name,
                                                   record['matched_original_loss_control']['statistics'])
        else:
            record['matched_original_loss_control'] = None
            record['control_note'] = 'No original-loss run at this step with matching seed/data/batch/lr/train mode/unfrozen layers; no unmatched causal loss comparison is asserted.'
        base = dict(checkpoint=name, run=run['name'], round=run['round'], step=checkpoint['step'],
                    object_draw_budget=checkpoint['step'] * args['batch_size'], variant=args['variant'],
                    loss=args['loss'], temperature=args.get('temperature') if args['loss'] in ('contrast', 'prototype') else None,
                    learning_rate=args['lr'], batch_size=args['batch_size'], seed=args['seed'],
                    train_mode=args.get('train_mode', 'head'), unfreeze_last=args.get('unfreeze_last', 0),
                    trainable_parameters=run['config']['trainable_parameters'],
                    training_pool='2048' if Path(args['data']).name == 'large_train_manifest.json' else '512',
                    run_complete=run['complete'], matched_original_loss=chosen['name'] if chosen else None)
        log = next((row for row in run['training'] if row['step'] == checkpoint['step']), None)
        if log:
            base.update(actual_object_draws=log['draws'], unique_training_assets=log['unique_assets'])
        base.update(checkpoint['derived'])
        for metric in MAIN:
            stats = record['vs_initial']['metrics'][metric]
            base['delta_' + metric] = stats['delta']
            base['ci95low_' + metric], base['ci95high_' + metric] = stats['ci95']
        csv_checkpoints.append(base)
        for asset in ids:
            ref, cand = initial_rows[asset], checkpoint['rows'][asset]
            row = dict(checkpoint=name, asset_id=asset, source=cand['source'], k=cand['metrics']['k'],
                       gt_k_group=_k_group(cand['metrics']['k']))
            for metric in MAIN:
                a, count = components(ref, metric)
                b, _ = components(cand, metric)
                row[metric] = b / count if count else None
                row['delta_' + metric] = (b - a) / count if count else None
            csv_objects.append(row)
        for source in sorted({row['source'] for row in checkpoint['rows'].values()}):
            assets = [asset for asset in ids if initial_rows[asset]['source'] == source]
            for metric in MAIN:
                a = np.asarray([components(initial_rows[asset], metric) for asset in assets], float)
                b = np.asarray([components(checkpoint['rows'][asset], metric) for asset in assets], float)
                count = a[:, 1].sum()
                csv_sources.append(dict(checkpoint=name, source=source, objects=len(assets), metric=metric,
                                        reference=float(a[:, 0].sum() / count) if count else None,
                                        candidate=float(b[:, 0].sum() / count) if count else None,
                                        delta=float((b[:, 0] - a[:, 0]).sum() / count) if count else None))
        comparisons[name] = record
        if checkpoint['step'] and (args['loss'] == 'contrast' or args['variant'] == 'wide'):
            references = [('vs_initial', initial)]
            if chosen is not None:
                references.append(('matched_original_loss', chosen))
            if args['variant'] == 'wide':
                for other_name in _matching_controls(run, runs, original_loss=False):
                    candidate_key = f'{other_name}@{checkpoint["step"]:04d}'
                    if candidate_key in checkpoints:
                        references.append(('width_only', checkpoints[candidate_key]))
                        break
            for kind, reference in references:
                result = dict(kind=kind, candidate=name, reference=reference['name'], by_gt_k={})
                for group, assets in buckets.items():
                    cached = capacity_cache.get((reference['name'], name), {})
                    stats = cached.get(group) or paired_stats(reference['rows'], checkpoint['rows'], assets,
                                                              repetitions=repetitions, seed=seed)
                    result['by_gt_k'][group] = stats
                    csv_comparisons += _flatten_comparison('capacity_' + kind, reference['name'], name, stats, group)
                capacity.append(result)
    seed_pools = defaultdict(list)
    for name, run in runs.items():
        if run['checkpoints']:
            seed_pools[json.dumps(_configuration(run, seed=False), sort_keys=True)].append(name)
    seed_groups, csv_seeds = [], []
    for key, group_runs in seed_pools.items():
        if len({runs[name]['config']['arguments']['seed'] for name in group_runs}) < 2:
            continue
        result = dict(configuration=json.loads(key), runs=group_runs, steps=[])
        steps = sorted({checkpoints[name]['step'] for run in group_runs for name in runs[run]['checkpoints']})
        for step in steps:
            keys = [f'{name}@{step:04d}' for name in group_runs if f'{name}@{step:04d}' in checkpoints]
            if len(keys) < 2:
                continue
            point = dict(step=step, seeds=len(keys), checkpoints=keys, metrics={})
            for metric in MAIN:
                values = [checkpoints[name]['derived'][metric] for name in keys]
                stats = dict(mean=float(np.mean(values)), sample_std=float(np.std(values, ddof=1)),
                             minimum=float(min(values)), maximum=float(max(values)),
                             delta_mean_vs_initial=float(np.mean(values) - initial['derived'][metric]),
                             positive_seeds_vs_initial=sum(value > initial['derived'][metric] for value in values),
                             values=values)
                point['metrics'][metric] = stats
                csv_seeds.append(dict(group=' / '.join(group_runs), step=step, seeds=len(keys), metric=metric,
                                      **{k: v for k, v in stats.items() if k != 'values'}))
            result['steps'].append(point)
        seed_groups.append(result)
    feature_path = root / 'feature_conditioning_probe.json'
    feature_results = None
    if feature_path.exists():
        raw = json.loads(feature_path.read_text())
        identity = raw['methods']['identity']['summary']
        feature_results = dict(category='zero-training feature postprocessing diagnostic; not a trained architecture arm',
                               source=str(feature_path), protocol=raw['protocol'], methods={})
        for method, result in raw['methods'].items():
            feature_results['methods'][method] = dict(summary=result['summary'],
                delta_vs_identity={metric: result['summary'][metric] - identity[metric] for metric in MAIN
                                   if result['summary'].get(metric) is not None and identity.get(metric) is not None})
    definitions = dict(
        matched_part_miou='Compute IoU for each sampled GT part after maximum-overlap Hungarian matching, average within each object, then average64objects equally.',
        part_macro_miou='Pool every sampled GT part across64objects and give each part equal weight:573parts on this tune split. This differs from object-macro mIoU.',
        small_part_miou='Pool only GT parts occupying<=1% of the8192sampled surface points (<=81points), then average their IoU equally. Objects without small parts contribute no zero.',
        small_part_recall='The same pooled small parts, intersection / GT point count. It can rise without cleaner IoU, so report IoU and precision alongside recall.',
        small_part_precision='Derived audit metric: matched intersection / predicted point count, averaged over those same small GT parts.',
        tiny_part_miou='Pooled GT parts with<=64sampled points, distinct from the<=1% threshold.',
        gt='Independent source annotation parts, never merged by rigid group. Only GT parts present in the fixed area-uniform surface sample count; sample fractions approximate surface area.',
        matching='Hungarian maximizes point overlap, not IoU. Both methods use oracle K = sampled GT part count; this is a segmentation diagnostic, not automatic part-count inference.',
        prototype_probe='GT support/query diagnostic: per-part disjoint support max128points builds GT prototypes; remaining points test class separation. It uses labels and is not a deployable segmentation result.',
        bootstrap='Paired percentile bootstrap resamples64complete objects; pooled part metrics recompute sum/count within resampled objects. This accounts for within-object dependence but not training-seed uncertainty.',
        selection='Every checkpoint here uses the same64tune objects. Best-step selection and many comparisons make apparent gains optimistic; intervals are exploratory, with no multiplicity correction.',
        budget='Steps are optimizer updates. R5 changes both batch2→8 and training pool512→2048, so R4→R5 differences cannot isolate batch size alone.')
    best_by_run = []
    for run in runs.values():
        candidates = [checkpoints[name] for name in run['checkpoints'] if checkpoints[name]['step'] > 0]
        if candidates:
            best = max(candidates, key=lambda row: row['summary']['matched_part_miou'])
            best_by_run.append(dict(run=run['name'], checkpoint=best['name'], summary=best['summary'],
                                    complete=run['complete'], vs_initial=comparisons[best['name']]['vs_initial']))
    report = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(),
                  scope='fixed tune64 only; no confirmation evaluation/predictions opened',
                  rerun='Running this script again automatically includes newly completed R6 eval_NNNN reports.',
                  bootstrap_repetitions=repetitions, bootstrap_seed=seed, inputs=inputs,
                  initial_reference=initial['name'], metric_definitions=definitions,
                  metric_audit=dict(max_absolute_summary_recomputation_error=audit_max,
                    initial_counts={key: initial['derived'][key] for key in
                        ('objects', 'part_count', 'small_part_count', 'small_part_objects', 'tiny_part_count', 'tiny_part_objects')},
                    gt_k_groups={group: len(assets) for group, assets in buckets.items()}),
                  runs={name: dict(config=run['config'], complete=run['complete'], checkpoints=run['checkpoints'],
                                  training_coverage=run['training'][-1] if run['training'] else None)
                        for name, run in runs.items()},
                  checkpoints=csv_checkpoints, comparisons=comparisons, best_by_run=best_by_run,
                  capacity_comparisons=capacity, training_seed_variability=seed_groups,
                  feature_postprocessing=feature_results)
    report['figures'] = figures(root, runs, checkpoints, initial, comparisons, seed_groups, capacity)
    _write_csv(root / 'tuning_checkpoints.csv', csv_checkpoints)
    _write_csv(root / 'tuning_comparisons.csv', csv_comparisons)
    _write_csv(root / 'tuning_seed_variability.csv', csv_seeds)
    _write_csv(root / 'tuning_object_deltas.csv', csv_objects)
    _write_csv(root / 'tuning_source_deltas.csv', csv_sources)
    (root / 'tuning_analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    _html(root, report)
    print('WROTE', root / 'tuning_analysis.json', 'checkpoints=', len(checkpoints), 'runs=', len(runs), flush=True)
    return report


def _html(root, report):
    rows = []
    for row in sorted(report['checkpoints'], key=lambda x: x['matched_part_miou'], reverse=True):
        rows.append('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in
            [row['checkpoint'], row['loss'], row['variant'], row['seed'], row['batch_size'], row['training_pool'],
             f'{row["ari"]:.4f}', f'{row["matched_part_miou"]:.4f}', f'{row["delta_matched_part_miou"]:+.4f}',
             f'{row["small_part_miou"]:.4f}', f'{row["prototype_probe_ari"]:.4f}']) + '</tr>')
    definitions = ''.join(f'<dt>{html.escape(key)}</dt><dd>{html.escape(value)}</dd>'
                           for key, value in report['metric_definitions'].items())
    images = ''.join(f'<a href="{path}"><img loading="lazy" src="{path}"></a>' for path in report['figures'])
    text = f'''<!doctype html><meta charset="utf-8"><title>V2 tune experiments</title><style>
body{{font:14px system-ui;background:#f5f7fa;color:#17212b;margin:30px}}main{{max-width:1600px;margin:auto}}table{{border-collapse:collapse;background:white;width:100%;font-size:12px}}th,td{{padding:8px;border:1px solid #dde3e9;text-align:left}}th{{background:#e9eef4;position:sticky;top:0}}img{{max-width:100%;height:auto;background:white;margin:24px 0}}dt{{font-weight:600;margin-top:14px}}dd{{margin:5px 0 0;line-height:1.5}}a{{color:#225ea8}}
</style><main><h1>V2 tuning analysis · R1–R6</h1><p>{html.escape(report['scope'])}. Snapshot {report['snapshot_utc']}. Best checkpoints are selected on tune and should be treated as exploratory.</p>
<p><a href="tuning_analysis.json">Full JSON</a> · <a href="tuning_checkpoints.csv">Checkpoints CSV</a> · <a href="tuning_comparisons.csv">Paired comparisons CSV</a> · <a href="tuning_seed_variability.csv">Training seeds CSV</a> · <a href="tuning_source_deltas.csv">Source deltas CSV</a></p>
<h2>All completed tune checkpoints, sorted by mIoU</h2><table><thead><tr>{''.join('<th>'+x+'</th>' for x in ['Checkpoint','Loss','Architecture','Seed','Batch','Pool','ARI','Object mIoU','ΔmIoU','Small part IoU','GT probe ARI'])}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Figures</h2>{images}<h2>Metric definitions and limits</h2><dl>{definitions}</dl></main>'''
    (root / 'tune_overview.html').write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bootstrap-repetitions', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261026)
    args = parser.parse_args()
    analyze(args.root, repetitions=args.bootstrap_repetitions, seed=args.seed)
