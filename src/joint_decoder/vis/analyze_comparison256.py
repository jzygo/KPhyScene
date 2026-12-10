#!/usr/bin/env python3
"""Concise paired numerical analysis of the fixed 256-object comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import numpy as np

METHODS = ('partfield', 'v2_7000', 'v2_8000')
OBJECT_METRICS = ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou')
PART_METRICS = ('part_macro_miou', 'small_part_miou', 'small_part_recall', 'tiny_part_miou')
DEFAULT_ROOT = Path('/data/jizy/phys_world_outputs/particulate/compare256_partfield_v2_7000_8000')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def audit_checkpoints(output):
    import torch
    reports = {}
    shapes = {}
    for step in (7000, 8000):
        path = Path(f'/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_{step:08d}.pt')
        before = path.stat()
        payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        assert payload['step'] == step and payload['contract'] == 'unified_vecset_part_embedding_v2'
        state = payload['model']
        normal_keys = sorted(key for key in state if key.startswith('normal_embed.'))
        assert len(normal_keys) == 4, normal_keys
        shapes[str(step)] = {name: list(value.shape) for name, value in state.items()}
        report = dict(checkpoint=str(path), step=payload['step'], contract=payload['contract'],
            bytes=before.st_size, mtime_ns=before.st_mtime_ns, config=payload['config'],
            world_size=payload.get('world_size'), optimizer_steps=payload.get('optimizer_steps'),
            model_state_tensors=len(state), model_state_elements=sum(value.numel() for value in state.values()),
            normal_keys=normal_keys, normal_parameters=sum(state[key].numel() for key in normal_keys),
            normal_last_layer_nonzero=int(torch.count_nonzero(state['normal_embed.2.weight'])),
            input='8192 local XYZ plus corresponding unit source-face normals',
            output_dimension=payload['config']['model']['output_dim'],
            tensor_loading='CPU mmap; optimizer tensor data not accessed')
        del state, payload
        report['sha256'] = sha256(path)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Checkpoint changed during audit'
        reports[str(step)] = report
        print('AUDIT', step, report['sha256'], flush=True)
    manifest_path = Path('/data/jizy/phys_world_outputs/particulate/v2_optimization/data/final_confirm_manifest.json')
    original = json.loads(manifest_path.read_text())
    assets, sources, splits = [], [], []
    for cache in original['confirm']:
        with np.load(cache, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata'].item()))
        asset = metadata['asset_id']
        for checkpoint in reports.values():
            config = checkpoint['config']['data']
            value = hashlib.sha256(f"{config['split_seed']}:{asset}".encode()).digest()
            is_val = int.from_bytes(value[:8], 'big') / 2 ** 64 < config['validation_fraction']
            assert is_val, asset
        assets.append(asset)
        sources.append(metadata.get('source', metadata.get('source_dataset')))
        splits.append(metadata.get('split'))
    assert len(assets) == 256 and len(set(assets)) == 256
    output_report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), checkpoints=reports,
        state_key_shapes_identical=shapes['7000'] == shapes['8000'],
        model_config_identical=reports['7000']['config']['model'] == reports['8000']['config']['model'],
        data_config_identical=reports['7000']['config']['data'] == reports['8000']['config']['data'],
        confirmation=dict(source_manifest=str(manifest_path), source_manifest_sha256=sha256(manifest_path),
            count=len(assets), unique_assets=len(set(assets)), validated_hash_split='all 256 validation for both current checkpoints',
            source_counts=dict(Counter(sources)), cached_split_counts=dict(Counter(splits))),
        note='These paths are the current normals-aware 7000/8000 models, not the historical XYZ-only checkpoint predictions with identical step names.')
    write_json(output / 'checkpoint_audit.json', output_report)
    return output_report


def parts_for(record, metric):
    parts = record['metrics']['per_part']
    if metric.startswith('small_'):
        parts = [part for part in parts if part['fraction'] <= .01]
    elif metric.startswith('tiny_'):
        parts = [part for part in parts if part['count'] <= 64]
    key = 'recall' if metric.endswith('recall') else 'iou'
    return np.asarray([part[key] for part in parts], dtype=np.float64)


def summary(records):
    result = dict(objects=len(records), failed_objects=0)
    for metric in OBJECT_METRICS:
        result[metric] = float(np.mean([row['metrics'][metric] for row in records]))
    for metric in PART_METRICS:
        values = [parts_for(row, metric) for row in records]
        values = np.concatenate(values) if values else np.empty(0)
        result[metric] = float(values.mean()) if len(values) else None
    result['part_count'] = sum(len(row['metrics']['per_part']) for row in records)
    result['small_part_count'] = sum(len(parts_for(row, 'small_part_miou')) for row in records)
    result['tiny_part_count'] = sum(len(parts_for(row, 'tiny_part_miou')) for row in records)
    if all('prototype_probe' in row for row in records):
        for name in ('ari', 'accuracy', 'part_miou'):
            values = [row['prototype_probe'].get(name) for row in records]
            values = [value for value in values if value is not None]
            result['prototype_probe_' + name] = float(np.mean(values)) if values else None
    return result


def paired(before, after, iterations=20000, seed=93):
    assert [row['asset_id'] for row in before] == [row['asset_id'] for row in after]
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(before), size=(iterations, len(before)))
    output = dict(objects=len(before), metrics={})
    for metric in (*OBJECT_METRICS, *PART_METRICS):
        if metric in OBJECT_METRICS:
            a = np.asarray([row['metrics'][metric] for row in before], dtype=np.float64)
            b = np.asarray([row['metrics'][metric] for row in after], dtype=np.float64)
            delta = b - a
            boot = delta[ids].mean(1)
            means = (float(a.mean()), float(b.mean()))
        else:
            aa, bb = [parts_for(row, metric) for row in before], [parts_for(row, metric) for row in after]
            counts = np.asarray([len(values) for values in aa])
            assert np.array_equal(counts, [len(values) for values in bb])
            if counts.sum() == 0:
                output['metrics'][metric] = None
                continue
            asum, bsum = np.asarray([v.sum() for v in aa]), np.asarray([v.sum() for v in bb])
            denominators = counts[ids].sum(1)
            valid = denominators > 0
            boot = (bsum - asum)[ids].sum(1)[valid] / denominators[valid]
            present = counts > 0
            delta = (bsum - asum)[present] / counts[present]
            means = (float(asum.sum() / counts.sum()), float(bsum.sum() / counts.sum()))
        output['metrics'][metric] = dict(before=means[0], after=means[1], delta=means[1] - means[0],
            ci95=np.quantile(boot, [.025, .975]).tolist(), median_object_delta=float(np.median(delta)),
            improved=int((delta > 1e-4).sum()), regressed=int((delta < -1e-4).sum()),
            tied=int((np.abs(delta) <= 1e-4).sum()), objects_with_metric=len(delta))
    return output


def collect(root):
    manifest = json.loads((root / 'inputs_manifest.json').read_text())
    items = manifest['items']
    assert len(items) == 256 and len({row['asset_id'] for row in items}) == 256
    records = {method: [] for method in METHODS}
    for item in items:
        reference = None
        for method in METHODS:
            path = root / 'predictions' / method / (item['key'] + '.json')
            row = json.loads(path.read_text())
            assert row['asset_id'] == item['asset_id'] and row['status'] == 'success', path
            row.setdefault('index', item['index'])
            row.setdefault('key', item['key'])
            row.setdefault('source', item.get('source', item.get('source_dataset')))
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as data:
                current = {name: np.asarray(data[name]) for name in ('points', 'labels', 'source_part_ids', 'fit_ids')}
            if reference is None:
                reference = current
            else:
                for name, values in current.items():
                    assert np.array_equal(values, reference[name]), (item['key'], method, name)
            assert row['metrics']['k'] == len(np.unique(current['labels']))
            assert len(row['metrics']['per_part']) == row['metrics']['k']
            records[method].append(row)
    return manifest, records


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_stability(root):
    path = root / 'stability_7000_vs_8000.json'
    if not path.exists():
        return
    stability = json.loads(path.read_text())
    result = json.loads((root / 'summary.json').read_text())
    result['clustering_stability_7000_vs_8000'] = dict(
        evidence=str(path), protocol=stability['protocol'], summary=stability['summary'])
    write_json(root / 'summary.json', result)
    marker = '\n六聚类seed稳定性复核（只重聚类，原seed93图片不变）：'
    text = (root / 'analysis.txt').read_text().split(marker)[0].rstrip()
    lines = [marker]
    for metric in ('ari', 'matched_part_miou'):
        current = stability['summary']
        before = current['baseline'][metric]['object_macro_mean_over_seeds']
        after = current['candidate'][metric]['object_macro_mean_over_seeds']
        effect = current['paired'][metric]
        lo, hi = effect['bootstrap95_object_paired']
        lines.append(f"{metric}: 7000={before:.6f}, 8000={after:.6f}; Δ={effect['mean_delta']:+.6f}; 95%CI[{lo:+.6f},{hi:+.6f}]")
    lines.append('固定seed0/1/2/3/4/93、n_init5；先对每物体跨seed平均，再按256物体配对bootstrap，不把seed当独立样本。')
    (root / 'analysis.txt').write_text(text + '\n'.join(lines) + '\n')


def analyze(root):
    manifest, records = collect(root)
    methods = {name: summary(rows) for name, rows in records.items()}
    comparisons = {'v2_8000_vs_v2_7000': ('v2_7000', 'v2_8000'),
                   'v2_7000_vs_partfield': ('partfield', 'v2_7000'),
                   'v2_8000_vs_partfield': ('partfield', 'v2_8000')}
    overall = {key: paired(records[a], records[b]) for key, (a, b) in comparisons.items()}
    groups = {'source': {}, 'part_count': {}}
    sources = sorted({row['source'] for row in records['partfield']})
    filters = {'source': {source: lambda row, s=source: row['source'] == s for source in sources},
               'part_count': {'<=8': lambda row: row['metrics']['k'] <= 8,
                              '9-16': lambda row: 9 <= row['metrics']['k'] <= 16,
                              '>16': lambda row: row['metrics']['k'] > 16}}
    for kind, predicates in filters.items():
        for label, predicate in predicates.items():
            selected = {method: [row for row in rows if predicate(row)] for method, rows in records.items()}
            if not selected['partfield']:
                continue
            groups[kind][label] = dict(methods={m: summary(rows) for m, rows in selected.items()},
                comparisons={key: paired(selected[a], selected[b]) for key, (a, b) in comparisons.items()})
    counts = Counter(row['source'] for row in records['partfield'])
    output = dict(objects=256, methods=methods, comparisons=overall, groups=groups,
        protocol=dict(network_inputs={'partfield': '40000 area-uniform encoder points, same8192 query XYZ',
                'v2_7000': 'same8192 XYZ + source-face normals', 'v2_8000': 'same8192 XYZ + source-face normals'},
            oracle_k=True, gt_enters_network=False, fit_points=4096, kmeans_seed=93, kmeans_n_init=5,
            paired_bootstrap_iterations=20000, bootstrap_unit='object; pooled part sums/counts reweighted together',
            source_counts=dict(counts), split='all 256 are validation under seed93 and fraction.1',
            points_gt_source_ids_fit_ids_exactly_equal_between_all_models=True,
            matched_part_miou='mean GT-part IoU within object, then mean over objects',
            part_macro_miou='mean over all sampled GT parts',
            small='<=1 percent of8192 sampled points', tiny='<=64 sampled points',
            caveat='Fixed validation set used for prior experiments; this is model comparison, not a newly unseen test set.'))
    write_json(root / 'summary.json', output)
    write_csv(root / 'summary.csv', [dict(method=method, **values) for method, values in methods.items()])
    flat = []
    for index in range(256):
        original = records['partfield'][index]
        row = {name: original[name] for name in ('index', 'key', 'asset_id', 'source')}
        row['parts'] = original['metrics']['k']
        for method in METHODS:
            for metric in OBJECT_METRICS:
                row[f'{method}_{metric}'] = records[method][index]['metrics'][metric]
        for name, (a, b) in comparisons.items():
            for metric in ('ari', 'matched_part_miou'):
                row[f'{name}_delta_{metric}'] = records[b][index]['metrics'][metric] - records[a][index]['metrics'][metric]
        flat.append(row)
    write_csv(root / 'per_object.csv', flat)
    lines = ['256物体比较：PartField、当前法线版v2 7000/8000',
             '同256验证物体、相同8192查询点、相同4096聚类拟合点；KMeans seed93/n_init5，GT部件数K已知。',
             'PartField使用40000编码点；两个v2使用8192 XYZ+原三角面法线。GT不进入网络。',
             '原始指标：']
    for method, values in methods.items():
        lines.append(f"{method}: ARI {values['ari']:.6f}; mIoU {values['matched_part_miou']:.6f}; NMI {values['nmi']:.6f}; small IoU {values['small_part_miou']:.6f}; tiny IoU {values['tiny_part_miou']:.6f}")
    lines.append('\n配对比较（后者减前者，以物体重采样20000次）：')
    for name, comparison in overall.items():
        for metric in ('ari', 'matched_part_miou'):
            result = comparison['metrics'][metric]
            lo, hi = result['ci95']
            lines.append(f"{name} {metric}: delta {result['delta']:+.6f}; 95%CI [{lo:+.6f},{hi:+.6f}]; 改善/退步/持平 {result['improved']}/{result['regressed']}/{result['tied']}")
    lines.append('\n8000相对7000，按来源：')
    for source, group in groups['source'].items():
        comparison = group['comparisons']['v2_8000_vs_v2_7000']['metrics']
        lines.append(f"{source} n={group['methods']['partfield']['objects']}: ΔARI {comparison['ari']['delta']:+.6f}; ΔmIoU {comparison['matched_part_miou']['delta']:+.6f}")
    lines.append('\n8000相对7000，按部件数（探索性分组）：')
    for label, group in groups['part_count'].items():
        result = group['comparisons']['v2_8000_vs_v2_7000']['metrics']['matched_part_miou']
        lo, hi = result['ci95']
        lines.append(f"K{label} n={group['methods']['partfield']['objects']}: ΔmIoU {result['delta']:+.6f}; 95%CI[{lo:+.6f},{hi:+.6f}]")
    lines.append('mIoU先在物体内平均部件，再平均物体；small指<=1%采样点，tiny指<=64点。两类小部件的7000→8000差值区间均包含零，不能据微小均值变化称已改善。')
    lines.append('\n每8物体一页的32张完整对比图在pages/；逐物体数值见per_object.csv，完整分组见summary.json。')
    lines.append('95%区间反映这256对象上的配对波动；不代表不同训练随机种子的稳定性。该固定验证集用于过往比较，不是本轮新抽取的独立测试集。')
    (root / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    append_stability(root)
    print(json.dumps(methods, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        audit_checkpoints(args.root)
    else:
        analyze(args.root)


if __name__ == '__main__':
    main()
