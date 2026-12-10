#!/usr/bin/env python3
"""CPU six-column mesh/point gallery, using unchanged historical query points."""
from __future__ import annotations

import argparse
import colorsys
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
import hashlib
import html
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import numpy as np
from PIL import Image, ImageDraw, ImageFont

METHODS = ('partfield', 'v2_7000', 'v2_11000', 'v2_contrast200', 'v2_updated6000')
TITLES = ('Dataset GT', 'PartField', 'v2 old 7000', 'v2 old 11000',
          'v2 contrast +200', 'v2 updated 6000')
VIEWS = ((35., 25.), (215., 25.))
_LIBRARY = None


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def projection(points, azimuth, elevation):
    azimuth, elevation = np.deg2rad([azimuth, elevation])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.])
    up = np.array([-np.sin(elevation) * np.cos(azimuth),
                   -np.sin(elevation) * np.sin(azimuth), np.cos(elevation)])
    camera = np.array([np.cos(elevation) * np.cos(azimuth),
                       np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    return points @ np.stack([right, up, camera], axis=1), camera


def build_library():
    source = Path(__file__).with_name('cpu_mesh_rasterizer.cpp')
    signature = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    target = Path(tempfile.gettempdir()) / f'partseg_cpu_rasterizer_{signature}.so'
    if not target.exists():
        temporary = Path(str(target) + f'.{os.getpid()}.tmp')
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                        str(source), '-o', str(temporary)], check=True)
        temporary.replace(target)
    return target


def rasterize(xyz, faces, side):
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = ctypes.CDLL(str(build_library()))
        _LIBRARY.rasterize_faces.argtypes = [ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        _LIBRARY.rasterize_faces.restype = None
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    result = np.empty((side, side), dtype=np.int32)
    _LIBRARY.rasterize_faces(xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(faces), side, side,
        result.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
    return result


def palette(count):
    return np.rint(np.asarray([colorsys.hsv_to_rgb((.08 + i * .61803398875) % 1,
        .64, .89) for i in range(count)]) * 255).astype(np.uint8)


def prediction_path(directory, row):
    path = Path(row.get('prediction', f'predictions/{row["key"]}.npz'))
    return path if path.is_absolute() else directory / path


def screen_coordinates(projected, center, extent, side):
    result = projected.copy()
    result[:, 0] = ((projected[:, 0] - center[0]) / (2 * extent) + .5) * side
    result[:, 1] = (.5 - (projected[:, 1] - center[1]) / (2 * extent)) * side
    return result


def frame(base, records, side, kind):
    top, bottom = 112, 72
    image = Image.new('RGB', (side * 6, top + side * 2 + bottom), '#f5f7fa')
    draw = ImageDraw.Draw(image)
    draw.text((15, 10), f'{base["index"]:02d}  {base["asset_id"]}', fill='#17212b', font=font(20))
    draw.text((15, 39), f'{base["category"]} | {base["source_dataset"]} | '
              f'K={base["sampled_part_count"]} | original split: {base["v2_split"]} | '
              f'two identical views, full {kind}', fill='#526172', font=font(15))
    for column, title in enumerate(TITLES):
        draw.text((column * side + 12, 72), title, fill='#223e5c', font=font(20))
        if column:
            metrics = records[METHODS[column - 1]]['metrics']
            draw.text((column * side + 12, top + side * 2 + 8),
                      f'ARI {metrics["ari"]:.3f} | mIoU {metrics["matched_part_miou"]:.3f}',
                      fill='#223e5c', font=font(17))
    draw.text((12, top + side * 2 + 8), 'Dataset GT labels', fill='#526172', font=font(17))
    footer = ('GT mesh face labels are exact; predicted mesh colors are propagated from the same '
              '8192 query points by nearest point.' if kind == 'mesh' else
              'Identical 8192 points and fixed views; labels from oracle-K clustering. Colors matched to GT; no spatial smoothing.')
    draw.text((12, top + side * 2 + 42), footer, fill='#526172', font=font(15))
    return image


def render_one(job):
    output, baseline, base, directories, records, side, render_mesh = job
    output, baseline = Path(output), Path(baseline)
    folder = output / 'objects' / base['key']
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(baseline / base['embeddings']) as payload:
        points = payload['points'].astype(np.float32)
        gt = payload['gt_labels'].astype(np.int32)
        original_part_ids = payload['gt_part_ids']
        fit_ids = payload['fit_point_indices']
    labels = [gt]
    for method in METHODS:
        with np.load(prediction_path(Path(directories[method]), records[method])) as payload:
            if not np.array_equal(points, payload['points']):
                raise ValueError(f'{base["asset_id"]} {method}: XYZ differs')
            if not np.array_equal(gt, payload['labels']):
                raise ValueError(f'{base["asset_id"]} {method}: GT differs')
            if not np.array_equal(fit_ids, payload['fit_ids']):
                raise ValueError(f'{base["asset_id"]} {method}: fit point IDs differ')
            labels.append(payload['aligned'].astype(np.int32))
    with np.load(baseline / base['mesh_labels']) as payload:
        vertices = payload['vertices'].astype(np.float64)
        faces = payload['faces'].astype(np.int32)
        face_gt = payload['gt_face_parts']
        nearest = payload['nearest_query_point']
    all_ids = np.unique(face_gt)
    colors = palette(len(all_ids))
    original_to_color = {int(part): index for index, part in enumerate(all_ids)}
    sample_colors = np.asarray([original_to_color[int(part)] for part in original_part_ids])
    point_colors = [colors[sample_colors[label]] for label in labels]
    all_projected = [projection(vertices, *view) for view in VIEWS]
    centers = [(xyz[:, :2].min(0) + xyz[:, :2].max(0)) * .5 for xyz, _ in all_projected]
    extent = max(max(np.ptp(xyz[:, :2], axis=0)) for xyz, _ in all_projected) * .55
    extent = max(extent, 1e-5)
    point_image = frame(base, records, side, 'point cloud')
    for view_index, view in enumerate(VIEWS):
        xyz, _ = projection(points, *view)
        screen = screen_coordinates(xyz, centers[view_index], extent, side)
        order = np.argsort(screen[:, 2], kind='stable')
        for column in range(6):
            panel = Image.new('RGB', (side, side), 'white')
            draw = ImageDraw.Draw(panel)
            for index in order:
                x, y = screen[index, :2]
                draw.ellipse((x - 1.1, y - 1.1, x + 1.1, y + 1.1),
                             fill=tuple(point_colors[column][index]))
            draw.rectangle((0, 0, side - 1, side - 1), outline='#dce2e8', width=1)
            point_image.paste(panel, (column * side, 112 + view_index * side))
    point_image.save(folder / 'point_comparison.png')
    if render_mesh:
        face_colors = [colors[np.asarray([original_to_color[int(p)] for p in face_gt])]]
        face_colors += [point_colors[column][nearest] for column in range(1, 6)]
        edges_a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        edges_b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
        normals = np.cross(edges_a, edges_b)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        mesh_image = frame(base, records, side, 'mesh')
        for view_index, (xyz, camera) in enumerate(all_projected):
            # Shared z-buffer once per view. No GPU and no mesh decimation.
            scale = 2
            screen = screen_coordinates(xyz, centers[view_index], extent, side * scale)
            visible = rasterize(screen, faces, side * scale)
            mask = visible >= 0
            light = camera + np.array([.3, .1, .4])
            light /= np.linalg.norm(light)
            shade = .66 + .34 * np.abs(normals @ light)
            for column in range(6):
                pixels = np.full((side * scale, side * scale, 3), 255, dtype=np.uint8)
                ids = visible[mask]
                pixels[mask] = np.rint(face_colors[column][ids] * shade[ids, None]).astype(np.uint8)
                panel = Image.fromarray(pixels).resize((side, side), Image.Resampling.LANCZOS)
                ImageDraw.Draw(panel).rectangle((0, 0, side - 1, side - 1), outline='#dce2e8', width=1)
                mesh_image.paste(panel, (column * side, 112 + view_index * side))
        mesh_image.save(folder / 'mesh_comparison.png')
    row = {key: base[key] for key in ('index', 'key', 'asset_id', 'source_dataset', 'category', 'v2_split', 'sampled_part_count')}
    row['point_comparison'] = f'objects/{base["key"]}/point_comparison.png'
    row['mesh_comparison'] = f'objects/{base["key"]}/mesh_comparison.png' if render_mesh else None
    row['metrics'] = {method: records[method]['metrics'] for method in METHODS}
    row['delta_vs_11000'] = {metric: row['metrics']['v2_updated6000'][metric] - row['metrics']['v2_11000'][metric]
                            for metric in ('ari', 'matched_part_miou')}
    (folder / 'visualization.json').write_text(json.dumps(row, indent=2))
    return row


def write_report(output, rows, render_mesh):
    means = {method: {metric: float(np.mean([row['metrics'][method][metric] for row in rows]))
        for metric in ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou')} for method in METHODS}
    manifest = dict(objects=len(rows), methods=list(METHODS), means=means, rows=rows,
        rendering='CPU only; full mesh with shared per-view z-buffer; two fixed orthographic views',
        oracle_k=True, mesh_decimation=False, same_xyz_gt_and_fit_ids_verified=True,
        original_split_counts={split: sum(r['v2_split'] == split for r in rows) for split in ('train', 'validation')})
    (output / 'gallery_manifest.json').write_text(json.dumps(manifest, indent=2))
    csv_rows = []
    for row in rows:
        flat = {k: row[k] for k in ('index', 'asset_id', 'source_dataset', 'category', 'v2_split', 'sampled_part_count')}
        for method in METHODS:
            for metric in ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou'):
                flat[f'{method}_{metric}'] = row['metrics'][method][metric]
        csv_rows.append(flat)
    with (output / 'gallery_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    summary = ''.join(f'<tr><td>{html.escape(TITLES[i + 1])}</td><td>{means[m]["ari"]:.4f}</td><td>{means[m]["matched_part_miou"]:.4f}</td></tr>' for i, m in enumerate(METHODS))
    stability_paths = {method: output / f'stability_vs_{method}.json' for method in METHODS[:-1]}
    analysis_section = ''
    if all(path.exists() for path in stability_paths.values()):
        stability = {method: json.loads(path.read_text())['summary'] for method, path in stability_paths.items()}
        if any(report['objects'] != len(rows) for report in stability.values()):
            raise ValueError('Incomplete stability reports; refusing to include them in the gallery')
        stable_means = {method: report['baseline'] for method, report in stability.items()}
        stable_means['v2_updated6000'] = stability['v2_11000']['candidate']
        for report in stability.values():
            for metric in ('ari', 'matched_part_miou'):
                assert abs(report['candidate'][metric]['object_macro_mean_over_seeds'] -
                           stable_means['v2_updated6000'][metric]['object_macro_mean_over_seeds']) < 1e-10
        stable_rows = ''.join(f'<tr><td>{html.escape(TITLES[i + 1])}</td>'
            f'<td>{stable_means[method]["ari"]["object_macro_mean_over_seeds"]:.4f}</td>'
            f'<td>{stable_means[method]["matched_part_miou"]["object_macro_mean_over_seeds"]:.4f}</td></tr>'
            for i, method in enumerate(METHODS))
        effects = []
        for i, method in enumerate(METHODS[:-1]):
            paired = stability[method]['paired']
            values = []
            for metric in ('ari', 'matched_part_miou'):
                result = paired[metric]
                lower, upper = result['bootstrap95_object_paired']
                values.append(f'<td>{result["mean_delta"]:+.4f}</td><td>[{lower:+.4f}, {upper:+.4f}]</td>')
            effects.append(f'<tr><td><a href="stability_vs_{method}.json">新 6000 − {html.escape(TITLES[i + 1])}</a></td>' + ''.join(values) + '</tr>')
        analysis_links = []
        for name, label in [('analysis.txt', '指标解读与失败分析'), ('diagnostic_analysis.json', '完整诊断 JSON'),
                            ('checkpoint_audit.json', '新版 checkpoint 审计')]:
            if (output / name).exists():
                analysis_links.append(f'<a href="{name}">{label}</a>')
        analysis_section = '''<div class="intro"><h2>指标解读：均值略升，尚未证明稳定提升</h2>
<p>更新后的 6000 相对旧 11000 的均值略高，但六个聚类随机种子的物体配对置信区间包含零；与上一轮 contrast +200 基本持平，不能称为明确的全面提升。相对 PartField 的平均数也略高，同样缺少这 32 个对象上的统计把握。完整图库保留全部退步案例，不只展示平均数。</p>
<p><strong>输入差异：</strong>新版 v2 使用相同 XYZ 加原网格所属三角面的法线；旧 v2 仅使用 XYZ。PartField 沿用历史 40,000 个编码点，并查询相同的 8,192 个点。因此这既涉及更新权重，也涉及结构与输入变化，不是单纯训练步数的比较。</p>
<h2>六个聚类随机种子的均值</h2><p>固定拟合点，KMeans seed = 0 / 1 / 2 / 3 / 4 / 93；网络特征不变。该表与上面的单次 seed 93 表分开。下表的 95% 区间以物体为单位配对重采样，不能把六次聚类当成六倍独立对象。</p>
<table><tr><th>方法</th><th>平均 ARI</th><th>平均物体 mIoU</th></tr>STABLE_ROWS</table>
<table style="margin-top:16px"><tr><th>对比（链接为原始稳定性结果）</th><th>ΔARI</th><th>95% 区间</th><th>ΔmIoU</th><th>95% 区间</th></tr>EFFECTS</table>
<p>ANALYSIS_LINKS</p></div>'''.replace('STABLE_ROWS', stable_rows).replace('EFFECTS', ''.join(effects)).replace('ANALYSIS_LINKS', ' · '.join(analysis_links))
    cards = []
    for row in rows:
        key = html.escape(row['key'], quote=True)
        image = row['mesh_comparison'] or row['point_comparison']
        cards.append(f'''<article data-index="{row['index']}" data-ari="{row['delta_vs_11000']['ari']}" data-miou="{row['delta_vs_11000']['matched_part_miou']}" data-source="{html.escape(row['source_dataset'], quote=True)}">
<h2>{row['index']:02d} · {html.escape(row['asset_id'])}</h2><p>{html.escape(row['category'])} · {row['v2_split']} · K={row['sampled_part_count']} · new vs old 11000: ΔARI {row['delta_vs_11000']['ari']:+.3f}, ΔmIoU {row['delta_vs_11000']['matched_part_miou']:+.3f}</p>
<a class="main-link" href="{image}" target="_blank"><img loading="lazy" src="{image}" data-mesh="{row['mesh_comparison'] or row['point_comparison']}" data-points="{row['point_comparison']}" alt="six methods, two identical views"></a>
<p><a href="{row['point_comparison']}" target="_blank">点云原图</a> · <a href="{row['mesh_comparison'] or row['point_comparison']}" target="_blank">完整网格原图</a> · <a href="objects/{key}/visualization.json">逐物体指标</a></p></article>''')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Updated v2 6000: fixed 32-object comparison</title><style>
body{font:15px system-ui,sans-serif;color:#17212b;background:#eef2f6;margin:25px}main{max-width:2200px;margin:auto}h1{font-size:26px}h2{font-size:17px;overflow-wrap:anywhere}article,.intro{background:white;border:1px solid #dce3ea;border-radius:8px;padding:18px;margin:18px 0}img{width:100%;height:auto}a{color:#2466a1}table{border-collapse:collapse}td,th{border:1px solid #dce3ea;padding:7px 18px}.toolbar{position:sticky;top:0;z-index:2;background:#edf2f5f5;padding:14px;border-bottom:1px solid #b8c9d6;display:flex;gap:18px;align-items:center;flex-wrap:wrap}select{font:inherit;padding:5px}p{line-height:1.6}.small{font-size:13px;color:#596b79}</style><main>
<div class="intro"><h1>更新后的 v2 6000 与此前结果：相同 32 个物体</h1><p>从左到右：GT / PartField / 旧 v2 7000 / 旧 v2 11000 / 上一轮 contrast +200 / 更新后的 v2 6000。每张图上下为两个固定视角，所有方法使用同一批 8192 查询点、相同聚类拟合点与 GT 匹配颜色。网格保留完整三角形，预测颜色由查询点传播至网格，GT 网格颜色直接来自标注。</p>
<p><strong>Oracle-K 诊断：</strong>聚类使用真实部件数；GT 不进入网络。原样本含 26 个训练对象、6 个验证对象，不能当作独立测试集。新版训练划分以新的推理协议为准。所有物体均展示，包含退步案例。</p>
<h2>固定 KMeans seed 93</h2><table><tr><th>方法</th><th>ARI</th><th>物体平均 mIoU</th></tr>SUMMARY</table><p><a href="gallery_metrics.csv">逐物体 CSV</a> · <a href="gallery_manifest.json">图库核验与指标</a> · <a href="summary.json">完整推理比较报告</a> · <a href="protocol.json">推理协议</a></p></div>
ANALYSIS_SECTION
<div class="toolbar"><label>图像 <select id="image-kind"><option value="mesh">完整网格</option><option value="points">原始查询点</option></select></label><label>排序 <select id="sort"><option value="index">原始顺序</option><option value="miou-desc">相对旧 11000：mIoU 提升最多</option><option value="miou-asc">相对旧 11000：mIoU 退步最多</option><option value="ari-desc">ARI 提升最多</option><option value="ari-asc">ARI 退步最多</option><option value="source">数据来源</option></select></label><span>32 / 32 物体全部保留；点击图像可放大</span></div><section id="gallery">CARDS</section>
<p class="small">CPU 渲染，不使用 GPU。点云按照视深排序绘制；网格逐三角形计算共享深度缓冲，没有简化或额外空间平滑。颜色和相机在方法之间保持一致。</p></main><script>
const gallery=document.querySelector('#gallery'),cards=[...gallery.children];document.querySelector('#sort').onchange=e=>{const mode=e.target.value;gallery.replaceChildren(...[...cards].sort((a,b)=>{if(mode==='index')return a.dataset.index-b.dataset.index;if(mode==='source')return a.dataset.source.localeCompare(b.dataset.source)||a.dataset.index-b.dataset.index;const[key,dir]=mode.split('-');return(a.dataset[key]-b.dataset[key])*(dir==='desc'?-1:1)||a.dataset.index-b.dataset.index}))};document.querySelector('#image-kind').onchange=e=>{document.querySelectorAll('article img').forEach(img=>{img.src=img.dataset[e.target.value];img.closest('a').href=img.src})};</script></html>'''
    (output / 'index.html').write_text(page.replace('SUMMARY', summary).replace('ANALYSIS_SECTION', analysis_section).replace('CARDS', ''.join(cards)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_updated6000_comparison'))
    parser.add_argument('--baseline', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/segmentation_comparison'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--side', type=int, default=400)
    parser.add_argument('--points-only', action='store_true')
    parser.add_argument('--html-only', action='store_true', help='refresh existing gallery tables and analysis without rendering images')
    args = parser.parse_args()
    if args.html_only:
        manifest = json.loads((args.output / 'gallery_manifest.json').read_text())
        write_report(args.output, manifest['rows'], not args.points_only)
        print('UPDATED', args.output / 'index.html', flush=True)
        return
    old = json.loads((args.baseline / 'summary.json').read_text())['samples']
    maps, directories = {}, {}
    for method in METHODS:
        directory = args.output / 'evaluations' / method
        report = json.loads((directory / 'summary.json').read_text())
        if any(r.get('status') != 'success' for r in report['objects']):
            raise ValueError(f'{method}: failed rows')
        maps[method] = {row['asset_id']: row for row in report['objects']}
        if maps[method].keys() != {r['asset_id'] for r in old}:
            raise ValueError(f'{method}: object set differs from original 32')
        directories[method] = str(directory)
    if not args.points_only:
        build_library()
        # Two coincident triangles: the nearer (+z) triangle must win every pixel.
        xyz = np.array([[1, 1, 1], [7, 1, 1], [1, 7, 1], [1, 1, 2], [7, 1, 2], [1, 7, 2.]])
        visible = rasterize(xyz, np.array([[0, 1, 2], [3, 4, 5]], np.int32), 9)
        assert set(np.unique(visible)) == {-1, 1}
    jobs = [(str(args.output), str(args.baseline), row, directories,
             {m: maps[m][row['asset_id']] for m in METHODS}, args.side, not args.points_only) for row in old]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for row in pool.map(render_one, jobs):
            rows.append(row)
            print('RENDER', len(rows), '/', len(jobs), row['key'], flush=True)
    write_report(args.output, rows, not args.points_only)
    print('WROTE', args.output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
