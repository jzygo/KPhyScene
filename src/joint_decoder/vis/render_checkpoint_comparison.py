#!/usr/bin/env python3
"""Render saved GT / step-7000 / step-11000 fixed-point comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import html
import json
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image
from render_segmentation_comparison import capture_panels
from run_unified import write_json


def render_one(job):
    baseline, output, row = job
    baseline, output = Path(baseline), Path(output)
    key = row['key']
    with np.load(baseline / 'objects' / key / 'mesh_labels.npz') as mesh, \
         np.load(baseline / 'objects' / key / 'embeddings.npz') as old, \
         np.load(output / row['prediction']) as new:
        assert np.array_equal(old['points'], new['points'])
        assert np.array_equal(old['gt_labels'], new['gt_labels'])
        assert np.array_equal(old['fit_point_indices'], new['fit_point_indices'])
        ids = new['gt_part_ids']
        face_labels = [mesh['gt_face_parts'], mesh['v2_face_parts'],
                       ids[new['aligned'][mesh['nearest_query_point']]]]
        point_labels = [ids[new['gt_labels']], ids[old['v2_aligned']], ids[new['aligned']]]
        display = {**row, 'partfield': row['step7000'], 'pointseg_v2': row['step11000'],
                   'display_titles': ['Dataset GT', 'v2 checkpoint 7000', 'v2 checkpoint 11000'],
                   'display_subtitle': f'Oracle K={row["sampled_part_count"]} | identical XYZ and KMeans settings | split: {row["v2_split"]}'}
        images = capture_panels(mesh['vertices'], mesh['faces'], face_labels,
                                new['points'], point_labels, display)
    folder = output / 'objects' / key
    images['mesh'].save(folder / 'comparison.png')
    images['points'].save(folder / 'point_comparison.png')
    return {**row, 'comparison': f'objects/{key}/comparison.png',
            'point_comparison': f'objects/{key}/point_comparison.png'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_step7000_vs_11000'))
    args = parser.parse_args()
    report = json.loads((args.output / 'summary.json').read_text())
    protocol = json.loads((args.output / 'protocol.json').read_text())
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(render_one, (protocol['baseline'], str(args.output), row)) for row in report['samples']]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print('RENDER', len(rows), '/32', row['key'], flush=True)
    rows.sort(key=lambda r: r['index'])
    report['samples'] = rows
    write_json(args.output / 'summary.json', report)
    with (args.output / 'summary.csv').open('w') as stream:
        fields = ['index', 'asset_id', 'category', 'v2_split', 'ari7000', 'ari11000', 'delta_ari',
                  'miou7000', 'miou11000', 'delta_miou']
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in fields[:4]},
                             'ari7000': row['step7000']['ari'], 'ari11000': row['step11000']['ari'],
                             'delta_ari': row['delta']['ari'],
                             'miou7000': row['step7000']['matched_part_miou'],
                             'miou11000': row['step11000']['matched_part_miou'],
                             'delta_miou': row['delta']['matched_part_miou']})
    for start in range(0, 32, 8):
        atlas = Image.new('RGB', (1440, 2268), (235, 240, 246))
        for i, row in enumerate(rows[start:start + 8]):
            with Image.open(args.output / row['comparison']) as image:
                atlas.paste(image.resize((720, 567), Image.Resampling.LANCZOS),
                            ((i % 2) * 720, (i // 2) * 567))
        atlas.save(args.output / f'overview_{start // 8 + 1:02d}.png')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>v2: 7000 vs 11000</title>'
    page += '<style>body{margin:28px;background:#edf2f7;color:#21364c;font:16px system-ui}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:20px}article{background:white;border-radius:12px;padding:16px}img{width:100%}h2{font-size:18px}td,th{padding:10px 16px;border:1px solid #d4dce8}table{border-collapse:collapse}a{color:#2468a0}</style>'
    page += '<h1>v2 checkpoint 7000 → 11000</h1><p>32 个相同物体、相同 8192 个表面点、相同 FPS 随机起点和 KMeans 设置。左：GT；中：7000；右：11000。</p>'
    page += '<p>Oracle-K；含 26 个训练集对象、6 个验证集对象。</p><table><tr><th>指标</th><th>7000</th><th>11000</th><th>变化</th></tr>'
    for metric, values in report['overall'].items():
        page += f'<tr><td>{metric}</td><td>{values["step7000"]:.4f}</td><td>{values["step11000"]:.4f}</td><td>{values["delta"]:+.4f}</td></tr>'
    page += '</table><p><a href="summary.csv">逐物体 CSV</a> · <a href="summary.json">完整结果</a> · <a href="protocol.json">固定对比条件</a></p><main>'
    for row in rows:
        title = html.escape(f'{row["index"]:02d} · {row["category"]} · {row["v2_split"]}')
        page += f'<article><h2>{title} | ΔARI {row["delta"]["ari"]:+.3f}</h2><a href="{row["comparison"]}"><img loading="lazy" src="{row["comparison"]}"></a><p><a href="{row["point_comparison"]}">原始点云对照</a></p></article>'
    (args.output / 'index.html').write_text(page + '</main></html>')
    print('DONE: 32 fixed-checkpoint comparisons', flush=True)


if __name__ == '__main__':
    main()
