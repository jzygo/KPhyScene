#!/usr/bin/env python3
"""CPU point-cloud comparison gallery for two fixed v2 evaluation reports.

Every successful asset must occur in both reports, with identical XYZ and GT.
No example is selected by score; HTML sorting only rearranges the full set.
"""
from __future__ import annotations

import argparse
import colorsys
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import html
import json
import math
import multiprocessing
import os
from pathlib import Path
import re

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

VIEWS = ((35., 25.), (215., 25.))
METRICS = ('ari', 'nmi', 'matched_part_miou', 'matched_point_accuracy',
           'small_part_miou', 'small_part_recall', 'tiny_part_miou')


def _safe(value):
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(value))[:110]


def _load_report(path):
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    report = json.loads((directory / 'summary.json').read_text() if path.is_dir() else path.read_text())
    rows = report['objects']
    failures = [row for row in rows if row.get('status') != 'success']
    if failures:
        raise ValueError(f'{len(failures)} failed rows in {path}; refusing to omit assets silently')
    mapping = {row['asset_id']: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError(f'duplicate asset IDs in {path}')
    return directory, report, mapping


def _prediction_path(directory, row):
    path = Path(row.get('prediction', Path('predictions') / (row['key'] + '.npz')))
    return path if path.is_absolute() else directory / path


def _colors(count):
    initial = np.asarray(plt.get_cmap('tab20').colors)
    if count <= 20:
        return initial[:count]
    rest = [colorsys.hsv_to_rgb((index * .6180339887498949) % 1.,
                               .58 + .14 * (index % 3), .77 + .2 * (index % 2))
            for index in range(count - 20)]
    return np.concatenate([initial, np.asarray(rest)], axis=0)


def _project(points, azimuth, elevation):
    azimuth, elevation = np.deg2rad([azimuth, elevation])
    right = np.asarray([-np.sin(azimuth), np.cos(azimuth), 0.])
    up = np.asarray([-np.sin(elevation) * np.cos(azimuth),
                     -np.sin(elevation) * np.sin(azimuth), np.cos(elevation)])
    toward_camera = np.asarray([np.cos(elevation) * np.cos(azimuth),
                                np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    return points @ right, points @ up, points @ toward_camera


def _draw_axis_triad(axis, azimuth, elevation):
    x, y, _ = _project(np.eye(3), azimuth, elevation)
    for index, (name, color) in enumerate(zip('XYZ', ('#cf4747', '#44a66a', '#4975c4'))):
        start = np.asarray([.09, .10])
        end = start + .075 * np.asarray([x[index], y[index]])
        axis.annotate('', xy=end, xytext=start, xycoords='axes fraction',
                      arrowprops=dict(arrowstyle='-|>', lw=1.2, color=color, shrinkA=0, shrinkB=0))
        axis.text(*(end + np.asarray([.008, .003])), name, color=color, fontsize=7,
                  transform=axis.transAxes, va='center')


def _render_one(job):
    baseline_dir, candidate_dir, output, base, candidate, labels, dpi, point_size = job
    asset = base['asset_id']
    with np.load(_prediction_path(Path(baseline_dir), base), allow_pickle=False) as data:
        points = np.asarray(data['points'], dtype=np.float32)
        gt = np.asarray(data['labels'], dtype=np.int32)
        original = np.asarray(data['aligned'], dtype=np.int32)
    with np.load(_prediction_path(Path(candidate_dir), candidate), allow_pickle=False) as data:
        other_points = np.asarray(data['points'], dtype=np.float32)
        other_gt = np.asarray(data['labels'], dtype=np.int32)
        optimized = np.asarray(data['aligned'], dtype=np.int32)
    if points.shape != other_points.shape or not np.allclose(points, other_points, rtol=0, atol=1e-7):
        raise ValueError(f'{asset}: point coordinates differ between evaluations')
    if not np.array_equal(gt, other_gt):
        raise ValueError(f'{asset}: GT labels differ between evaluations')
    if any(len(array) != len(points) for array in (gt, original, optimized)):
        raise ValueError(f'{asset}: label and point counts differ')
    ids = np.unique(gt)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError(f'{asset}: expected compact GT-aligned part labels')
    if min(original.min(), optimized.min()) < 0 or max(original.max(), optimized.max()) >= len(ids):
        raise ValueError(f'{asset}: predictions are not aligned to compact GT colors')
    palette = _colors(len(ids))
    display_labels = [gt, original, optimized]
    base_metrics, candidate_metrics = base['metrics'], candidate['metrics']
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.1), dpi=dpi)
    fig.patch.set_facecolor('#f7f8fa')
    title = f'{asset}  |  {base.get("source", base.get("source_dataset", ""))}  |  {len(ids)} GT parts'
    fig.suptitle(title, fontsize=12, y=.985, color='#17212b')
    column_titles = [f'GT  |  {len(points):,} surface points',
        f'{labels[0]}\nARI {base_metrics["ari"]:.3f}  |  mIoU {base_metrics["matched_part_miou"]:.3f}',
        f'{labels[1]}\nARI {candidate_metrics["ari"]:.3f}  |  mIoU {candidate_metrics["matched_part_miou"]:.3f}']
    projections = [_project(points, azimuth, elevation) for azimuth, elevation in VIEWS]
    extent = max(float(np.ptp(points, axis=0).max()) * .57,
                 max(max(float(np.ptp(x)), float(np.ptp(y))) for x, y, _ in projections) * .54,
                 1e-3)
    for view_index, ((azimuth, elevation), (x, y, depth)) in enumerate(zip(VIEWS, projections)):
        order = np.argsort(depth, kind='stable')
        # A single square bound is shared by all methods and both views.
        center = np.asarray([float(x.min() + x.max()) / 2, float(y.min() + y.max()) / 2])
        for column in range(3):
            axis = axes[view_index, column]
            axis.set_facecolor('white')
            axis.scatter(x[order], y[order], c=palette[display_labels[column][order]],
                         s=point_size, marker='o', linewidths=0, edgecolors='none', rasterized=True)
            axis.set_xlim(center[0] - extent, center[0] + extent)
            axis.set_ylim(center[1] - extent, center[1] + extent)
            axis.set_aspect('equal')
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color('#e0e4e8')
            _draw_axis_triad(axis, azimuth, elevation)
            if view_index == 0:
                axis.set_title(column_titles[column], fontsize=10, pad=11, color='#17212b')
            if column == 0:
                axis.set_ylabel(f'View {view_index + 1}\naz {azimuth:.0f}°, el {elevation:.0f}°',
                                fontsize=9, labelpad=12, color='#56616d')
    delta_ari = candidate_metrics['ari'] - base_metrics['ari']
    delta_miou = candidate_metrics['matched_part_miou'] - base_metrics['matched_part_miou']
    fig.text(.5, .017, f'Δ ARI {delta_ari:+.3f}  |  Δ mIoU {delta_miou:+.3f}  |  '
             'Same points, views and GT-aligned colors; oracle K for both methods.',
             ha='center', fontsize=9, color='#56616d')
    fig.subplots_adjust(left=.045, right=.99, bottom=.055, top=.885, wspace=.07, hspace=.08)
    key = _safe(base.get('key', asset)) + '_' + hashlib.sha256(asset.encode()).hexdigest()[:6]
    relative_image = f'objects/{key}.png'
    fig.savefig(Path(output) / relative_image, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    row = dict(asset_id=asset, source=base.get('source', base.get('source_dataset', 'unknown')),
               key=base.get('key', asset), k=len(ids), point_count=len(points),
               largest_gt_part_fraction=float(np.bincount(gt).max() / len(gt)), image=relative_image)
    for metric in METRICS:
        a, b = base_metrics.get(metric), candidate_metrics.get(metric)
        row['baseline_' + metric] = a
        row['candidate_' + metric] = b
        row['delta_' + metric] = b - a if a is not None and b is not None else None
    return row


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _contact_sheets(output, rows, *, per_page=8):
    relative_paths = []
    columns, thumb_width, thumb_height = 2, 1000, 563
    font = ImageFont.load_default()
    for start in range(0, len(rows), per_page):
        group = rows[start:start + per_page]
        page = Image.new('RGB', (columns * thumb_width,
                         math.ceil(len(group) / columns) * (thumb_height + 32) + 38), '#eef1f4')
        draw = ImageDraw.Draw(page)
        draw.text((16, 12), f'All objects, original order  |  {start + 1}-{start + len(group)} / {len(rows)}  |  GT / Original / Optimized',
                  font=font, fill='#17212b')
        for index, row in enumerate(group):
            x = (index % columns) * thumb_width
            y = (index // columns) * (thumb_height + 32) + 38
            with Image.open(output / row['image']) as original:
                original.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
                page.paste(original, (x + (thumb_width - original.width) // 2, y))
            # Pillow's bitmap font is sufficient for the Latin asset identifiers.
            text = f'{start + index + 1:02d}  {row["source"]}  K={row["k"]}  dARI={row["delta_ari"]:+.3f}  dmIoU={row["delta_matched_part_miou"]:+.3f}'
            draw.text((x + 14, y + thumb_height + 9), text, font=font, fill='#17212b')
        relative = f'contact_sheets/page_{start // per_page + 1:02d}.jpg'
        page.save(output / relative, quality=93)
        relative_paths.append(relative)
    return relative_paths


def _write_html(output, rows, base_summary, candidate_summary, labels, sheets):
    def f(value):
        return '—' if value is None else f'{value:.4f}'
    cards = []
    for index, row in enumerate(rows):
        asset = html.escape(row['asset_id'])
        image = html.escape(row['image'], quote=True)
        source = html.escape(row['source'])
        cards.append(f'''<article class="card" data-index="{index}" data-source="{source}" data-k="{row['k']}" data-ari="{row['delta_ari']}" data-miou="{row['delta_matched_part_miou']}">
<div class="card-title"><span>{index + 1:02d}. {asset}</span><span>{source} · K={row['k']} · ΔARI {row['delta_ari']:+.4f} · ΔmIoU {row['delta_matched_part_miou']:+.4f}</span></div>
<a href="{image}" target="_blank"><img src="{image}" loading="lazy" alt="GT, original and optimized part labels for {asset}"></a></article>''')
    links = ' '.join(f'<a href="{html.escape(path, quote=True)}">{index + 1}</a>' for index, path in enumerate(sheets))
    payload = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Part segmentation: all fixed objects</title><style>
body{margin:0;background:#eef1f4;color:#17212b;font:15px system-ui,sans-serif}main{max-width:1600px;margin:30px auto;padding:0 20px}h1{font-size:25px;margin-bottom:10px}.description{max-width:1000px;line-height:1.6;color:#465260}.summary{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}.score{background:white;border:1px solid #dce2e8;border-radius:8px;padding:14px 20px;min-width:230px}.score strong{display:block;margin-bottom:6px}.toolbar{position:sticky;top:0;z-index:1;padding:14px;background:#eef1f4ed;backdrop-filter:blur(8px);border-bottom:1px solid #dce2e8;display:flex;gap:12px;align-items:center;flex-wrap:wrap}select{font:inherit;padding:7px;background:white;border:1px solid #bac5ce;border-radius:4px}a{color:#2562a8}.card{background:white;border:1px solid #dce2e8;border-radius:7px;overflow:hidden;margin:18px 0}.card-title{padding:12px 16px;display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;font-size:13px}.card img{display:block;width:100%;height:auto}.small{font-size:13px;color:#5f6d7a}table{border-collapse:collapse}td{padding:2px 18px 2px 0}
</style><main><h1>Part segmentation comparison · ALL_COUNT fixed objects</h1>
<p class="description">GT / BASE_LABEL / CANDIDATE_LABEL, each from two fixed opposite oblique views. Every object is shown, including regressions. Colors are aligned to GT with Hungarian matching; KMeans uses oracle GT part count. GT labels do not enter either network. Sorting changes display order only.</p>
<div class="summary"><div class="score"><strong>BASE_LABEL</strong>ARI BASE_ARI · mIoU BASE_MIOU</div><div class="score"><strong>CANDIDATE_LABEL</strong>ARI CANDIDATE_ARI · mIoU CANDIDATE_MIOU</div><div class="score"><strong>Paired mean change</strong>ΔARI DELTA_ARI · ΔmIoU DELTA_MIOU</div></div>
<div class="toolbar"><label>Sort <select id="sort"><option value="index">Original order</option><option value="miou-desc">Largest mIoU gain</option><option value="miou-asc">Largest mIoU regression</option><option value="ari-desc">Largest ARI gain</option><option value="ari-asc">Largest ARI regression</option><option value="source">Source / original order</option><option value="k-desc">Most GT parts</option></select></label><span>ALL_COUNT / ALL_COUNT objects retained</span><a href="metrics.csv">Per-object CSV</a><a href="summary.csv">Summary CSV</a><span>Contact sheets: SHEET_LINKS</span></div>
<section id="gallery">CARDS</section><p class="small">The point images use orthographic projection, depth-sorted opaque samples and the same cameras within every comparison. Surface sampling can omit geometry thinner than the fixed 8192 samples. Click any image for full resolution.</p></main>
<script>const gallery=document.querySelector('#gallery');const cards=Array.from(gallery.children);document.querySelector('#sort').addEventListener('change',event=>{const mode=event.target.value;const sorted=[...cards].sort((a,b)=>{if(mode==='source')return a.dataset.source.localeCompare(b.dataset.source)||Number(a.dataset.index)-Number(b.dataset.index);if(mode==='index')return Number(a.dataset.index)-Number(b.dataset.index);const [key,direction]=mode.split('-');return (Number(a.dataset[key])-Number(b.dataset[key]))*(direction==='desc'?-1:1)||Number(a.dataset.index)-Number(b.dataset.index)});gallery.replaceChildren(...sorted)});</script></html>'''
    replacements = dict(ALL_COUNT=str(len(rows)), BASE_LABEL=html.escape(labels[0]),
                        CANDIDATE_LABEL=html.escape(labels[1]), BASE_ARI=f(base_summary['ari']),
                        BASE_MIOU=f(base_summary['matched_part_miou']),
                        CANDIDATE_ARI=f(candidate_summary['ari']),
                        CANDIDATE_MIOU=f(candidate_summary['matched_part_miou']),
                        DELTA_ARI=f(candidate_summary['ari'] - base_summary['ari']),
                        DELTA_MIOU=f(candidate_summary['matched_part_miou'] - base_summary['matched_part_miou']),
                        SHEET_LINKS=links, CARDS='\n'.join(cards))
    for key, value in replacements.items():
        payload = payload.replace(key, value)
    (output / 'index.html').write_text(payload)


def visualize(baseline, candidate, output, *, baseline_label='Original 11000',
              candidate_label='Optimized', workers=2, dpi=135, point_size=2.):
    baseline_dir, baseline_report, baseline_rows = _load_report(baseline)
    candidate_dir, candidate_report, candidate_rows = _load_report(candidate)
    if set(baseline_rows) != set(candidate_rows):
        raise ValueError('reports must have exactly the same asset IDs; no score-based selection is performed')
    if not baseline_rows:
        raise ValueError('empty comparison reports')
    output = Path(output)
    for directory in (output, output / 'objects', output / 'contact_sheets'):
        directory.mkdir(parents=True, exist_ok=True)
    labels = (baseline_label, candidate_label)
    ids = list(baseline_rows)  # Preserve the recorded evaluation order.
    jobs = [(str(baseline_dir), str(candidate_dir), str(output), baseline_rows[asset],
             candidate_rows[asset], labels, dpi, point_size) for asset in ids]
    if workers <= 1:
        rows = []
        for job in jobs:
            rows.append(_render_one(job))
            print(f'RENDER {len(rows)}/{len(jobs)} {rows[-1]["asset_id"]}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = []
            for row in pool.map(_render_one, jobs, chunksize=1):
                rows.append(row)
                print(f'RENDER {len(rows)}/{len(jobs)} {row["asset_id"]}', flush=True)
    _write_csv(output / 'metrics.csv', rows)
    summary_rows = []
    for metric in baseline_report['summary']:
        a, b = baseline_report['summary'][metric], candidate_report['summary'].get(metric)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            summary_rows.append(dict(metric=metric, baseline=a, candidate=b, delta=b - a))
    _write_csv(output / 'summary.csv', summary_rows)
    sheets = _contact_sheets(output, rows)
    _write_html(output, rows, baseline_report['summary'], candidate_report['summary'], labels, sheets)
    manifest = dict(baseline=str(baseline_dir), candidate=str(candidate_dir), objects=len(rows),
                    baseline_label=baseline_label, candidate_label=candidate_label,
                    all_assets_retained=True, views=[dict(azimuth=a, elevation=e) for a, e in VIEWS],
                    rendering='Matplotlib Agg CPU; depth-sorted orthographic point cloud; no mesh',
                    ground_truth='Hungarian-aligned part colors; oracle K; no GT enters model',
                    contact_sheets=sheets, rows=rows)
    (output / 'gallery_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print('WROTE', output / 'index.html', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-label', default='Original 11000')
    parser.add_argument('--candidate-label', default='Optimized')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--dpi', type=int, default=135)
    parser.add_argument('--point-size', type=float, default=2.)
    args = parser.parse_args()
    visualize(args.baseline, args.candidate, args.output, baseline_label=args.baseline_label,
              candidate_label=args.candidate_label, workers=args.workers,
              dpi=args.dpi, point_size=args.point_size)
