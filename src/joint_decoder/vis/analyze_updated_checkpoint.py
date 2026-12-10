#!/usr/bin/env python3
"""Read-only paired diagnosis for the fixed 32-object updated-checkpoint run."""
import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ['ari', 'matched_part_miou', 'matched_point_accuracy', 'nmi']
METHODS = ['partfield', 'v2_7000', 'v2_11000', 'v2_contrast200', 'v2_updated6000']


def paired(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    delta = b - a
    ids = np.random.default_rng(93).integers(len(delta), size=(20000, len(delta)))
    return dict(before=float(a.mean()), after=float(b.mean()), delta=float(delta.mean()),
                median_delta=float(np.median(delta)),
                ci95=np.quantile(delta[ids].mean(1), [.025, .975]).tolist(),
                improved=int((delta > 1e-8).sum()), regressed=int((delta < -1e-8).sum()),
                tied=int((np.abs(delta) <= 1e-8).sum()))


def pooled_part_summary(rows, group):
    per_object = []
    for row in rows:
        selected = [p for p in row['metrics']['per_part'] if
                    (group == 'all' or group == 'small' and p['fraction'] <= .01
                     or group == 'tiny' and p['count'] <= 64)]
        per_object.append(selected)
    flat = [p for parts in per_object for p in parts]
    result = {'parts': len(flat), 'objects': sum(bool(p) for p in per_object)}
    for metric in ['iou', 'recall', 'precision', 'best_cluster_iou']:
        result[metric] = float(np.mean([p[metric] for p in flat])) if flat else None
    result['zero_iou_parts'] = sum(p['iou'] == 0 for p in flat)
    return result, per_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_updated6000_comparison'))
    args = parser.parse_args()
    root = args.output
    reports = {name: json.loads((root / 'evaluations' / name / 'summary.json').read_text()) for name in METHODS}
    maps = {name: {r['asset_id']: r for r in d['objects']} for name, d in reports.items()}
    assets = list(maps['v2_updated6000'])
    assert all(set(mapping) == set(assets) for mapping in maps.values())
    current = maps['v2_updated6000']
    old_root = root.parent / 'segmentation_comparison'
    old_summary = json.loads((old_root / 'summary.json').read_text())
    old_11000 = json.loads((root.parent / 'v2_step7000_vs_11000/summary.json').read_text())
    old_contrast = json.loads((root.parent / 'v2_optimization/diagnostic_candidate/diagnostic32/summary.json').read_text())
    original_maps = {
        'partfield': {r['asset_id']: r['partfield'] for r in old_summary['samples']},
        'v2_7000': {r['asset_id']: r['pointseg_v2'] for r in old_summary['samples']},
        'v2_11000': {r['asset_id']: r['step11000'] for r in old_11000['samples']},
        'v2_contrast200': {r['asset_id']: r['metrics'] for r in old_contrast['objects']}}
    audit = {}
    for method, original in original_maps.items():
        errors = [abs(maps[method][asset]['metrics'][metric] - original[asset][metric])
                  for asset in assets for metric in METRICS]
        per_part_errors = [abs(a - b) for asset in assets for a, b in
                           zip(maps[method][asset]['metrics']['per_part_iou'], original[asset]['per_part_iou'])]
        audit[method] = {'objects': len(assets), 'max_metric_absolute_error': max(errors),
                         'max_per_part_iou_absolute_error': max(per_part_errors),
                         'exactly_preserved': max(errors + per_part_errors) == 0}
        assert audit[method]['exactly_preserved'], audit[method]
    groups = {'overall': {'all': assets},
              'source': {s: [a for a in assets if current[a]['source'] == s]
                         for s in sorted({current[a]['source'] for a in assets})},
              'split': {s: [a for a in assets if current[a]['split'] == s]
                        for s in ['train', 'validation']},
              'k': {label: [a for a in assets if low <= current[a]['metrics']['k'] <= high]
                    for label, low, high in [('<=8', 1, 8), ('9-16', 9, 16), ('>16', 17, 100000)]}}
    comparisons = {}
    for method in METHODS[:-1]:
        out = {}
        for group_type, values in groups.items():
            out[group_type] = {}
            for group, selected in values.items():
                if not selected:
                    continue
                out[group_type][group] = {'objects': len(selected), 'metrics': {
                    metric: paired([maps[method][a]['metrics'][metric] for a in selected],
                                   [current[a]['metrics'][metric] for a in selected])
                    for metric in METRICS}}
        objects = []
        for asset in assets:
            row = current[asset]
            objects.append(dict(asset_id=asset, key=row['key'], source=row['source'], split=row['split'],
                category=row['category'], k=row['metrics']['k'],
                before={m: maps[method][asset]['metrics'][m] for m in METRICS},
                after={m: row['metrics'][m] for m in METRICS},
                delta={m: row['metrics'][m] - maps[method][asset]['metrics'][m] for m in METRICS}))
        ordered = sorted(objects, key=lambda r: r['delta']['matched_part_miou'])
        out['examples'] = {'largest_miou_gains': ordered[-4:][::-1], 'largest_miou_regressions': ordered[:4]}
        out['influence'] = {}
        for metric in METRICS[:2]:
            ranked = sorted(objects, key=lambda r: r['delta'][metric], reverse=True)
            delta = np.array([r['delta'][metric] for r in ranked])
            out['influence'][metric] = {'largest_gain_asset': ranked[0]['asset_id'],
                'largest_gain': float(delta[0]), 'mean_delta_without_largest_gain_object': float(delta[1:].mean()),
                'note': 'Influence diagnostic only; not a replacement benchmark.'}
        comparisons[method] = out
    part_groups = {group: {} for group in ['all', 'small', 'tiny']}
    for group, values in part_groups.items():
        for method in METHODS:
            values[method], _ = pooled_part_summary([maps[method][a] for a in assets], group)
        _, new_objects = pooled_part_summary([current[a] for a in assets], group)
        counts = np.array([len(p) for p in new_objects])
        ids = np.random.default_rng(93).integers(len(assets), size=(20000, len(assets)))
        for method in METHODS[:-1]:
            _, old_objects = pooled_part_summary([maps[method][a] for a in assets], group)
            assert all(len(a) == len(b) for a, b in zip(new_objects, old_objects))
            values[method]['paired_vs_new'] = {}
            for metric in ['iou', 'recall', 'precision', 'best_cluster_iou']:
                delta_sums = np.array([sum(p[metric] for p in a) - sum(p[metric] for p in b)
                                      for a, b in zip(new_objects, old_objects)])
                denominator = counts[ids].sum(1)
                boot = delta_sums[ids].sum(1)[denominator > 0] / denominator[denominator > 0]
                values[method]['paired_vs_new'][metric] = {
                    'delta': float(delta_sums.sum() / counts.sum()),
                    'ci95_object_resampling': np.quantile(boot, [.025, .975]).tolist()}
    stability = {}
    for method in METHODS[:-1]:
        path = root / f'stability_vs_{method}.json'
        if path.exists():
            d = json.loads(path.read_text())
            stability[method] = {'path': path.name, 'summary': d['summary'], 'protocol': d['protocol']}
            seed_rows = {r['asset_id']: r for r in d['objects']}
            stability[method]['influence'] = {}
            for metric in METRICS[:2]:
                ranked = sorted(d['objects'], key=lambda r: r['paired'][metric]['mean'], reverse=True)
                delta = np.array([r['paired'][metric]['mean'] for r in ranked])
                stability[method]['influence'][metric] = {
                    'largest_gain_asset': ranked[0]['asset_id'], 'largest_gain': float(delta[0]),
                    'mean_delta_without_largest_gain_object': float(delta[1:].mean()),
                    'note': 'Influence diagnostic only; all32 remains the reported main result.'}
            stability[method]['subgroups'] = {}
            for group_type in ['source', 'split', 'k']:
                stability[method]['subgroups'][group_type] = {}
                for group, selected in groups[group_type].items():
                    if selected:
                        stability[method]['subgroups'][group_type][group] = {
                            'objects': len(selected), 'metrics': {
                                metric: paired([seed_rows[a]['baseline']['summary'][metric]['mean'] for a in selected],
                                               [seed_rows[a]['candidate']['summary'][metric]['mean'] for a in selected])
                                for metric in METRICS[:2]}}
    report = dict(protocol={'objects': 32, 'train': 26, 'validation': 6,
        'primary_clustering': 'Historical seed93 predictions retained byte-for-byte; new model same oracleK KMeans n_init5,4096 fit points.',
        'multi_seed': '0,1,2,3,4,93 on fixed saved features; this measures clustering, not training-seed variability.',
        'confidence': 'Object-paired bootstrap 20,000; subgroup intervals are exploratory and not multiplicity corrected.',
        'small': '<=1% of 8192 area-uniform surface points', 'tiny': '<=64 sampled points',
        'interpretation': 'New6000 adds mesh-face normals and comes from a different training trajectory/stage; cannot attribute score changes solely to normals.'},
        historical_metric_audit=audit, summaries={m: reports[m]['summary'] for m in METHODS},
        comparisons=comparisons, part_groups=part_groups, multi_seed_stability=stability,
        gt_prototype_probe={m: {k:v for k,v in reports[m]['summary'].items() if k.startswith('prototype_probe_')} for m in METHODS})
    (root / 'diagnostic_analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = ['更新6000权重：固定32物体诊断', '',
        '结论：新6000的部分平均指标略高，但尚无稳定整体提升证据；与上一轮contrast200基本持平，极小/小部件不如该候选。',
        '32物体中26个属于训练划分、6个属于验证划分；所有聚类给定真实部件数K，此处不是独立泛化测试或自动部件数预测。',
        '新版增加132,608参数的表面法线编码分支；同时训练轨迹/阶段不同，不能将差异直接归因于法线。', '',
        '固定历史聚类seed93（物体平均）：']
    for method in METHODS:
        s=reports[method]['summary']
        lines.append(f"{method}: ARI={s['ari']:.6f}; mIoU={s['matched_part_miou']:.6f}; small IoU={s['small_part_miou']:.6f}; tiny IoU={s['tiny_part_miou']:.6f}")
    lines += ['', '六个聚类seed平均与配对95%区间：']
    for method, d in stability.items():
        s=d['summary']
        for metric in METRICS[:2]:
            p=s['paired'][metric]
            lines.append(f"vs {method}, {metric}: {s['baseline'][metric]['object_macro_mean_over_seeds']:.6f} -> {s['candidate'][metric]['object_macro_mean_over_seeds']:.6f}; delta={p['mean_delta']:+.6f}; CI={p['bootstrap95_object_paired']}; 改善/退步={p['objects_improved_gt_1e-4']}/{p['objects_regressed_lt_minus1e-4']}")
    for method in ['v2_11000', 'v2_contrast200', 'partfield']:
        lines += ['', f'相对 {method} 的固定seed分组（新减旧）：']
        for group_type in ['source', 'split', 'k']:
            for group, d in comparisons[method][group_type].items():
                lines.append(f"{group_type}={group}, n={d['objects']}: delta ARI={d['metrics']['ari']['delta']:+.6f}, delta mIoU={d['metrics']['matched_part_miou']['delta']:+.6f}")
        for direction, examples in comparisons[method]['examples'].items():
            lines.append(direction + ':')
            for row in examples:
                lines.append(f"  {row['asset_id']} ({row['category']}, {row['split']}, K={row['k']}): mIoU {row['before']['matched_part_miou']:.4f}->{row['after']['matched_part_miou']:.4f}; ARI {row['before']['ari']:.4f}->{row['after']['ari']:.4f}")
    lines += ['', '小部件与表示诊断：',
        '新6000有186个small和174个tiny可见GT部件。small IoU略高于旧11000，但低于contrast200；完整分组CI见JSON。',
        f"GT辅助原型probe ARI: 旧11000={reports['v2_11000']['summary']['prototype_probe_ari']:.6f}, contrast200={reports['v2_contrast200']['summary']['prototype_probe_ari']:.6f}, 新6000={reports['v2_updated6000']['summary']['prototype_probe_ari']:.6f}。未显示全面更强的表示可分性。", 
        'GT原型probe使用标注支持点，只用于诊断，不能当成实际部署分割结果。', '',
        '历史核对：四种历史方法的32个物体四项主指标及每部件IoU，均与原始保存summary逐项完全相等，最大差为0。',
        '所有分组和关键例子的数值均在diagnostic_analysis.json；全部物体图见index.html。']
    lines += ['', '单例影响检查（仅解释均值，不替代全部32对象主结果）：']
    for method in ['v2_11000', 'v2_contrast200']:
        for metric in METRICS[:2]:
            value=comparisons[method]['influence'][metric]
            lines.append(f"固定seed vs {method}, {metric}: 最大改善对象{value['largest_gain_asset']}, 单例delta={value['largest_gain']:+.6f}; 余31平均delta={value['mean_delta_without_largest_gain_object']:+.6f}")
            if method in stability:
                value=stability[method]['influence'][metric]
                lines.append(f"六seed vs {method}, {metric}: 最大改善对象{value['largest_gain_asset']}, 单例delta={value['largest_gain']:+.6f}; 余31平均delta={value['mean_delta_without_largest_gain_object']:+.6f}")
    (root / 'analysis.txt').write_text('\n'.join(lines)+'\n')
    print('WROTE', root / 'diagnostic_analysis.json', root / 'analysis.txt')
    print(json.dumps({m: comparisons[m]['influence'] for m in ['v2_11000', 'v2_contrast200']},indent=2))


if __name__ == '__main__':
    main()
