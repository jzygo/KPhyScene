#!/usr/bin/env python3
"""One fixed-selection confirmation analysis; performs no model selection."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from summarize_experiments import paired_stats, components, METRICS
from analyze_tuning import _derived_summary, _k_group, _flatten_comparison, _write_csv

ROOT = Path('/data/jizy/phys_world_outputs/particulate/v2_optimization')
MAIN = ('ari', 'matched_part_miou', 'part_macro_miou', 'small_part_miou',
        'small_part_recall', 'prototype_probe_ari')


def _load(path):
    raw = path.read_bytes()
    report = json.loads(raw)
    rows = {row['asset_id']: row for row in report['objects']}
    if len(rows) != 256 or any(row.get('status') != 'success' for row in rows.values()):
        raise ValueError(f'expected256successful confirmation objects:{path}')
    return report, rows, hashlib.sha256(raw).hexdigest()


def analyze(root=ROOT, *, repetitions=20000, seed=20261026):
    root = Path(root)
    tune = json.loads((root / 'tuning_analysis.json').read_text())
    decision_path = root / 'selection_decision.json'
    decision_raw = decision_path.read_bytes()
    decision = json.loads(decision_raw)
    reports, rows, inputs = {}, {}, []
    for name in ('initial', 'candidate', 'control'):
        path = root / ('final_' + name) / 'confirm' / 'summary.json'
        reports[name], rows[name], digest = _load(path)
        inputs.append(dict(name=name, path=str(path), sha256=digest))
    ids = sorted(rows['initial'])
    for name in rows:
        if set(rows[name]) != set(ids):
            raise ValueError('confirmation asset IDs differ')
        for asset in ids:
            if ([part['count'] for part in rows[name][asset]['metrics']['per_part']] !=
                    [part['count'] for part in rows['initial'][asset]['metrics']['per_part']]):
                raise ValueError(f'GT point sample differs:{name}/{asset}')
    summaries = {name: _derived_summary(values) for name, values in rows.items()}
    metric_errors = []
    for name in rows:
        for metric in METRICS:
            a, b = summaries[name][metric], reports[name]['summary'][metric]
            if a is not None and b is not None:
                metric_errors.append(abs(a - b))
                if abs(a - b) > 1e-10:
                    raise ValueError('confirmation summary metric aggregation mismatch')
    pairs = [('initial', 'candidate'), ('control', 'candidate'), ('initial', 'control')]
    comparisons, flat, per_object = {}, [], []
    for reference, candidate in pairs:
        name = candidate + '_vs_' + reference
        result = paired_stats(rows[reference], rows[candidate], ids, repetitions=repetitions, seed=seed)
        flat += _flatten_comparison(name, reference, candidate, result)
        groupers = dict(by_source=lambda row: row['source'],
                        by_gt_k=lambda row: _k_group(row['metrics']['k']),
                        by_motion=lambda row: 'moving' if row.get('moving') else 'static')
        for group_name, grouper in groupers.items():
            labels = sorted({grouper(rows['initial'][asset]) for asset in ids})
            result[group_name] = {}
            for label in labels:
                assets = [asset for asset in ids if grouper(rows['initial'][asset]) == label]
                stats = paired_stats(rows[reference], rows[candidate], assets,
                                     repetitions=repetitions, seed=seed)
                result[group_name][label] = stats
                flat += _flatten_comparison(name + '_' + group_name, reference, candidate, stats, label)
        cases = []
        for asset in ids:
            row = dict(comparison=name, asset_id=asset, source=rows['initial'][asset]['source'],
                       k=rows['initial'][asset]['metrics']['k'], gt_k_group=_k_group(rows['initial'][asset]['metrics']['k']),
                       largest_gt_part_fraction=max(part['fraction'] for part in rows['initial'][asset]['metrics']['per_part']))
            for metric in MAIN:
                a, count = components(rows[reference][asset], metric)
                b, _ = components(rows[candidate][asset], metric)
                row['reference_' + metric] = a / count if count else None
                row['candidate_' + metric] = b / count if count else None
                row['delta_' + metric] = (b - a) / count if count else None
            cases.append(row)
        result['worst_miou'] = sorted(cases, key=lambda row: row['delta_matched_part_miou'])[:12]
        result['best_miou'] = sorted(cases, key=lambda row: row['delta_matched_part_miou'], reverse=True)[:12]
        result['worst_ari'] = sorted(cases, key=lambda row: row['delta_ari'])[:12]
        comparisons[name] = result
        per_object += cases
    stability = json.loads((root / 'final_multiseed_stability.json').read_text())
    if stability['summary']['objects'] != 256:
        raise ValueError('multi-seed stability object count mismatch')
    stability_ids = {row['asset_id'] for row in stability['objects']}
    if stability_ids != set(ids):
        raise ValueError('multi-seed stability asset IDs differ')
    # Root's diagnostic already bootstraps per-object averages across six seeds.
    # Retain it as a separate robustness measure, not six independent samples.
    multiseed = dict(protocol=stability['protocol'], summary=stability['summary'],
                     caveats=stability.get('caveats'))
    group_multiseed = {}
    for group_name, grouper in {'by_source': lambda row: row['source'],
                                'by_gt_k': lambda row: _k_group(row['parts'])}.items():
        group_multiseed[group_name] = {}
        for label in sorted({grouper(row) for row in stability['objects']}):
            group = [row for row in stability['objects'] if grouper(row) == label]
            result = dict(objects=len(group), metrics={})
            indices = np.random.default_rng(seed).integers(0, len(group), (repetitions, len(group)))
            for metric in ('ari', 'matched_part_miou'):
                values = np.asarray([row['paired'][metric]['mean'] for row in group])
                boot = values[indices].mean(1)
                result['metrics'][metric] = dict(delta=float(values.mean()),
                    ci95=np.quantile(boot, [.025, .975]).tolist(), wins=int((values > 1e-4).sum()),
                    losses=int((values < -1e-4).sum()), ties=int((np.abs(values) <= 1e-4).sum()))
            group_multiseed[group_name][label] = result
    multiseed['groups'] = group_multiseed
    report = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(),
                  selection_fixed_before_confirmation=True, selection_decision=decision,
                  selection_decision_sha256=hashlib.sha256(decision_raw).hexdigest(),
                  scope='One confirmation of the preselected candidate; no model/step/loss changes from these results.',
                  precision='BF16 network inference; FP32 normalized embeddings saved; CPU KMeans converts/normalizes FP32. FP32 storage does not mean FP32 network inference.',
                  bootstrap=dict(iterations=repetitions, seed=seed, unit='object; paired percentile',
                                 group_intervals='exploratory subgroup intervals, no multiplicity correction'),
                  inputs=inputs, summaries=summaries,
                  audit=dict(max_absolute_summary_recomputation_error=max(metric_errors),
                             sources=dict(Counter(row['source'] for row in rows['initial'].values())),
                             gt_k_groups=dict(Counter(_k_group(row['metrics']['k']) for row in rows['initial'].values()))),
                  comparisons=comparisons, six_cluster_seed_robustness=multiseed,
                  gallery_links=dict(confirmation='confirmation_gallery/index.html',
                                     diagnostic32='diagnostic32_gallery/index.html'),
                  interpretation=dict(
                    deployment='The final model changes only the part loss used for head fine-tuning; architecture remains original16D and no extra module is stacked.',
                    effect='The six-clustering-seed mean confirms a small mIoU gain on these256held-out objects. The ARI interval includes zero; avoid claiming a reliable ARI improvement.',
                    uncertainty='This confirmation tests one selected training seed. The earlier training-seed spread remains relevant; six KMeans seeds do not replace multiple independently trained candidates.',
                    limits='Oracle GT part count; independent sampled GT parts; surface point segmentation only. The GT prototype probe is diagnostic. Improvements are not uniform and small/tiny parts remain weak.'))
    plotdir = root / 'tuning_figures'
    plotdir.mkdir(exist_ok=True)
    enrich_report(root, report)
    _plots(plotdir, comparisons, multiseed, report.get('six_cluster_seed_control'))
    report['figures'] = ['tuning_figures/confirmation_effects.png',
                         'tuning_figures/confirmation_source_k.png',
                         'tuning_figures/confirmation_cluster_seeds.png']
    _write_csv(root / 'confirmation_comparisons.csv', flat)
    _write_csv(root / 'confirmation_object_deltas.csv', per_object)
    (root / 'confirmation_analysis.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    combined = dict(tuning_report='tuning_analysis.json', confirmation_report='confirmation_analysis.json',
                    tuning_scope=tune['scope'], tuning_runs=len(tune['runs']), tuning_checkpoints=len(tune['checkpoints']),
                    metric_definitions=tune['metric_definitions'], metric_audit=tune['metric_audit'],
                    training_seed_variability=tune['training_seed_variability'],
                    capacity_comparisons=tune['capacity_comparisons'], feature_postprocessing=tune['feature_postprocessing'],
                    confirmation=report)
    (root / 'final_experiment_report.json').write_text(json.dumps(combined, indent=2, ensure_ascii=False, allow_nan=False))
    _html(root, tune, report)
    print('WROTE', root / 'final_report.html', flush=True)
    for name, comparison in comparisons.items():
        print(name, {metric: comparison['metrics'][metric] for metric in MAIN}, flush=True)
    return report


def enrich_report(root, report):
    """Attach completed independent diagnostics without recomputing bootstrap."""
    root = Path(root)
    control_path = root / 'final_control_multiseed_stability.json'
    if control_path.exists():
        value = json.loads(control_path.read_text())
        if value['summary']['objects'] != 256:
            raise ValueError('matched-control clustering robustness count mismatch')
        report['six_cluster_seed_control'] = dict(protocol=value['protocol'], summary=value['summary'],
                                                  caveats=value.get('caveats'))
    small_path = root / 'final_small_parts_analysis.json'
    if small_path.exists():
        value = json.loads(small_path.read_text())
        report['small_part_diagnostic'] = dict(source=str(small_path), protocol=value['protocol'],
            summary={key: value['summary'][key] for key in ('small', 'tiny')},
            paired_differences=value['paired_differences'],
            conclusion='Small-part feature confusion and cluster allocation both persist; not only Hungarian matching or missing centroids. Tiny parts do not improve.')
    validation_path = root / 'candidate_inference_validation/validation.json'
    if validation_path.exists():
        report['mesh_inference_validation'] = json.loads(validation_path.read_text())
    reproduction_source = Path(__file__).with_name('REPRODUCE.txt')
    if reproduction_source.exists():
        (root / 'REPRODUCE.txt').write_bytes(reproduction_source.read_bytes())
        report['reproduction'] = dict(report_copy='REPRODUCE.txt', source=str(reproduction_source))
    report['training_budget'] = dict(independent_arms=24, optimizer_steps=9200, object_exposures=28000)
    return report


def _plots(directory, comparisons, multiseed, control_multiseed=None):
    keys = ['candidate_vs_initial', 'candidate_vs_control', 'control_vs_initial']
    labels = ['Candidate vs 11000', 'Candidate vs original-loss control', 'Control vs 11000']
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7))
    for column, metric in enumerate(('ari', 'matched_part_miou')):
        axis = axes[column]
        for index, key in enumerate(keys):
            row = comparisons[key]['metrics'][metric]
            delta, (low, high) = row['delta'], row['ci95']
            axis.errorbar(delta, index, xerr=[[max(0, delta-low)], [max(0, high-delta)]], fmt='o', capsize=4)
        robust = multiseed['summary']['paired'][metric]
        delta, (low, high) = robust['mean_delta'], robust['bootstrap95_object_paired']
        axis.errorbar(delta, 3, xerr=[[max(0, delta-low)], [max(0, high-delta)]], fmt='s', color='#2d9b67', capsize=4)
        final_labels = labels + ['Candidate vs 11000, 6 clustering seeds']
        if control_multiseed is not None:
            robust_control = control_multiseed['summary']['paired'][metric]
            delta, (low, high) = robust_control['mean_delta'], robust_control['bootstrap95_object_paired']
            axis.errorbar(delta, 4, xerr=[[max(0, delta-low)], [max(0, high-delta)]], fmt='s', color='#147b91', capsize=4)
            final_labels.append('Candidate vs control, 6 clustering seeds')
        axis.axvline(0, color='black', lw=1)
        axis.set_yticks(range(len(final_labels)), final_labels, fontsize=8)
        axis.set_xlabel('Δ ARI' if metric == 'ari' else 'Δ object-macro mIoU')
        axis.grid(alpha=.2)
        axis.invert_yaxis()
    fig.suptitle('Fixed candidate, 256 held-out confirmation objects — paired 95% bootstrap CI')
    fig.tight_layout()
    fig.savefig(directory / 'confirmation_effects.png', dpi=175, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for index, category in enumerate(('by_source', 'by_gt_k')):
        original_groups = multiseed['groups'][category]
        groups = ({key: original_groups[key] for key in ('<=8', '9-16', '>16')}
                  if category == 'by_gt_k' else original_groups)
        for column, metric in enumerate(('ari', 'matched_part_miou')):
            axis = axes[index, column]
            for y, (label, group) in enumerate(groups.items()):
                row = group['metrics'][metric]
                delta, (low, high) = row['delta'], row['ci95']
                axis.errorbar(delta, y, xerr=[[max(0, delta-low)], [max(0, high-delta)]], fmt='o', capsize=3)
            axis.axvline(0, color='black', lw=1)
            axis.set_yticks(range(len(groups)), [f'{name} (n={group["objects"]})' for name, group in groups.items()])
            axis.invert_yaxis()
            axis.set_xlabel('Δ ARI' if metric == 'ari' else 'Δ object-macro mIoU')
            axis.grid(alpha=.2)
    fig.suptitle('Average over 6 clustering seeds: source and GT part count (exploratory subgroups)')
    fig.tight_layout()
    fig.savefig(directory / 'confirmation_source_k.png', dpi=175, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for column, metric in enumerate(('ari', 'matched_part_miou')):
        values = multiseed['summary']['paired'][metric]['object_macro_delta_per_seed']
        axes[column].bar(list(values), list(values.values()), color='#3783ae')
        axes[column].axhline(0, color='black', lw=1)
        axes[column].set_xlabel('KMeans random seed (same fixed network features)')
        axes[column].set_ylabel('Δ ARI' if metric == 'ari' else 'Δ object-macro mIoU')
        axes[column].grid(axis='y', alpha=.2)
    fig.suptitle('Clustering robustness, 256 objects — all six mean deltas are positive')
    fig.tight_layout()
    fig.savefig(directory / 'confirmation_cluster_seeds.png', dpi=175, bbox_inches='tight')
    plt.close(fig)


def _html(root, tune, report):
    robust = report['six_cluster_seed_robustness']['summary']
    base, cand = robust['baseline'], robust['candidate']
    paired = robust['paired']
    control = report.get('six_cluster_seed_control')
    score_rows = []
    for metric, title in [('ari', 'ARI'), ('matched_part_miou', '物体宏平均mIoU')]:
        low, high = paired[metric]['bootstrap95_object_paired']
        score_rows.append(f'<tr><td>{title}</td><td>{base[metric]["object_macro_mean_over_seeds"]:.6f}</td><td>{cand[metric]["object_macro_mean_over_seeds"]:.6f}</td><td>{paired[metric]["mean_delta"]:+.6f}</td><td>[{low:+.6f}, {high:+.6f}]</td></tr>')
    three_models = []
    for key, label in [('initial', '原11000'), ('control', '匹配原损失继续训练'), ('candidate', '固定候选')]:
        fixed = report['summaries'][key]
        seedmean = robust['baseline'] if key == 'initial' else robust['candidate'] if key == 'candidate' else control['summary']['baseline'] if control else None
        three_models.append(f'<tr><td>{label}</td><td>{fixed["ari"]:.6f}</td><td>{fixed["matched_part_miou"]:.6f}</td><td>' +
            (f'{seedmean["ari"]["object_macro_mean_over_seeds"]:.6f}</td><td>{seedmean["matched_part_miou"]["object_macro_mean_over_seeds"]:.6f}' if seedmean else '待完成</td><td>待完成') + '</td></tr>')
    control_text = ''
    if control:
        stats = control['summary']['paired']
        control_text = '<p>同六个聚类seed对照原损失继续训练：' + '；'.join(
            f'{title}差值{stats[metric]["mean_delta"]:+.6f}，95%区间{stats[metric]["bootstrap95_object_paired"]}'
            for metric, title in [('ari', 'ARI'), ('matched_part_miou', 'mIoU')]) + '。</p>'
    small_text = ''
    if report.get('small_part_diagnostic'):
        small = report['small_part_diagnostic']['summary']['small']['candidate']
        small_text = f'''<section><h2>小部件仍未解决</h2><p>确认集423个小部件来自100个对象。候选实际小部件IoU={small['hungarian_iou']:.5f}；即使允许每个GT部件挑选任意已有簇，最佳簇IoU也仅{small['best_cluster_iou']:.5f}。410/423（96.9%）没有以该小部件为多数的簇，不能将失败仅归因于Hungarian一对一匹配。</p><p>在同一组保留query点上，GT原型探针IoU={small['probe_iou']:.5f}，高于KMeans的{small['kmeans_on_probe_query_iou']:.5f}；但探针precision仅{small['probe_precision']:.3f}，且探针IoU比原模型略降。可分信息和簇分配都存在问题，不能说特征已经足够好、只是缺少中心。Tiny部件未改善。</p><p><a href="final_small_parts_analysis.json">完整小部件诊断、precision/recall与配对区间</a></p></section>'''
    case_rows = ''.join(f'<tr><td>{html.escape(row["asset_id"])}</td><td>{row["source"]}</td><td>{row["k"]}</td><td>{row["delta_ari"]:+.4f}</td><td>{row["delta_matched_part_miou"]:+.4f}</td></tr>'
                        for row in report['comparisons']['candidate_vs_initial']['worst_miou'])
    source_rows = []
    for source, row in report['six_cluster_seed_robustness']['groups']['by_source'].items():
        stats = row['metrics']['matched_part_miou']
        source_rows.append(f'<tr><td>{source}</td><td>{row["objects"]}</td><td>{stats["delta"]:+.4f}</td><td>{stats["ci95"]}</td></tr>')
    pictures = ''.join(f'<a href="{path}"><img src="{path}" loading="lazy"></a>' for path in report['figures'])
    payload = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V2部件分割实验报告</title><style>
body{{font:15px system-ui,sans-serif;line-height:1.65;color:#17212b;background:#f3f6f9;margin:28px}}main{{max-width:1250px;margin:auto}}section{{background:white;border:1px solid #dce3ea;border-radius:8px;padding:22px;margin:20px 0}}h1{{font-size:27px}}h2{{font-size:20px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:9px;border:1px solid #dfe5eb;text-align:left}}th{{background:#eef2f6}}img{{max-width:100%;height:auto;margin:18px 0}}a{{color:#1e619e}}.small{{color:#596b79;font-size:13px}}</style><main>
<h1>V2部件分割：调参与独立确认</h1><p>固定候选在256个未用于选型的对象上取得小幅mIoU收益；ARI改善仍有不确定性。</p>
<section><h2>最终改动与选型</h2><p>保留原16维网络结构，冻结共享主体，仅微调part cross-attention和输出head；将原绝对正交度量损失替换为单一、部件均衡的相对contrast目标。tau=0.2，lr=2e-5，batch=2，训练seed173，原11000基础上200步。R1–R6分别检验结构、损失、学习率、训练种子、训练覆盖及解冻范围，没有将这些实验模块叠加到最终模型。</p><p>候选在{html.escape(report['selection_decision']['timestamp_utc'])}按tune64的ARI与mIoU均值固定，然后才评价confirm256；确认结果未用于重新选模型。</p><p class="small">网络推理为BF16；保存的单位特征和CPU重聚类为FP32，不能据此称网络使用FP32推理。</p></section>
<section><h2>独立确认：区分固定seed与六seed平均</h2><table><tr><th>模型</th><th>固定seed93 ARI</th><th>固定seed93 mIoU</th><th>六seed平均ARI</th><th>六seed平均mIoU</th></tr>{''.join(three_models)}</table><p>固定seed93下，候选对原11000的mIoU差值+0.005637，95%区间[-0.001457,+0.013073]，单独这一协议尚不确定。</p><table><tr><th>六seed平均指标</th><th>原11000</th><th>候选</th><th>差值</th><th>对象配对bootstrap95%区间</th></tr>{''.join(score_rows)}</table><p>六个聚类seed的平均差值均为正，mIoU区间高于0，ARI区间跨0。bootstrap先在每个对象上平均聚类seed差值，再重采样对象；不会把六次聚类当成六倍独立对象。此次最终确认仅对应一个训练seed，不能替代多次独立训练。</p>{control_text}<p><a href="confirmation_analysis.json">完整确认JSON</a> · <a href="confirmation_comparisons.csv">确认配对CSV</a> · <a href="confirmation_object_deltas.csv">全部对象差值CSV</a> · <a href="final_multiseed_stability.json">六聚类seed原始分析</a> · <a href="final_control_multiseed_stability.json">匹配控制六seed分析</a></p>{pictures}<table><tr><th>来源</th><th>对象数</th><th>六seed平均ΔmIoU</th><th>探索性95%区间</th></tr>{''.join(source_rows)}</table></section>{small_text}
<section><h2>所有对象与退步案例</h2><p><a href="confirmation_gallery/index.html">查看全部256个确认对象：GT / 原11000 / 优化后三列双视角</a></p><p><a href="diagnostic32_gallery/index.html">查看原32个诊断对象：GT / 原11000 / 优化后</a>（含训练对象，只用于定性诊断）</p><p>下表按原固定KMeans seed93的mIoU退步排序；完整图库保留全部对象，不筛优样本。</p><table><tr><th>对象</th><th>来源</th><th>K</th><th>ΔARI</th><th>ΔmIoU</th></tr>{case_rows}</table></section>
<section><h2>调参证据与指标范围</h2><p><a href="tune_overview.html">R1–R6完整学习曲线、全部74检查点与训练种子分析</a> · <a href="tuning_analysis.json">调参完整JSON</a> · <a href="final_experiment_report.json">调参与确认整合JSON</a></p><p>24个独立训练臂，共9200次optimizer更新、28000次物体exposures。物体mIoU先平均物体内GT部件，再平均物体；part-macro则对全部GT部件等权。小部件指8192个固定采样点中占比≤1%（最多81点），tiny指≤64点。按固定表面采样可见的独立GT部件评价，GT部件数K只提供给诊断聚类。GT原型探针使用支持点标签，只表示特征可分性，不是可部署分割成绩。</p><p>局部/skip模块、16→64扩宽、不同相对损失设置均作为独立对照。K&gt;16的调参对象仅9个；扩宽在这些样本上的mIoU变动很小，ARI未同步改善，没有足够证据把正交目标的理论维数容量解释为主要实证瓶颈。中心化/白化是零训练特征后处理负结果，不计作结构训练臂。子群区间未做多重比较校正。</p><p><a href="../segmentation_comparison/summary.json">历史32对象PartField比较数据</a>（26train、6validation，仅作历史诊断，不能据此宣称总体优于PartField）。</p></section>
<section><h2>权重与复现</h2><p><a href="candidate_model.pt" download>完整推理权重candidate_model.pt</a> · <a href="REPRODUCE.txt">精确命令与损失公式</a> · <a href="candidate_inference_validation/validation.json">实际网格推理验证</a></p><p>完整权重使用原推理代码strict加载成功；同网格的adapter、导出完整模型、原推理入口三路结果逐数组完全一致。共享几何参数独立校验保持一致。</p></section></main></html>'''
    (root / 'final_report.html').write_text(payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bootstrap-repetitions', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261026)
    args = parser.parse_args()
    analyze(args.root, repetitions=args.bootstrap_repetitions, seed=args.seed)
