#!/usr/bin/env python3
"""Shared-camera GT / PartField / pointseg-v2 mesh and point-cloud comparisons."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import colorsys
import csv
import html
import json
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from render_gifs import font, vtk_polydata


def label_colors(labels):
    labels = np.asarray(labels, dtype=int)
    palette = np.array([colorsys.hsv_to_rgb((.08 + i * .61803398875) % 1, .64, .89)
                        for i in range(int(labels.max()) + 1)])
    return np.rint(palette[labels] * 255).astype(np.uint8)


def capture_panels(vertices, faces, face_labels, points, point_labels, row):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    vtk.vtkObject.GlobalWarningDisplayOff()
    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(4)
    side = 480
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(.96, .973, .985)
    renderer.SetBackground2(1, 1, 1)
    renderer.GradientBackgroundOn()
    window = vtk.vtkEGLRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(side, side)
    window.SetMultiSamples(4)
    window.AddRenderer(renderer)
    mesh = vtk_polydata(vertices, faces)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(mesh)
    normals.SplittingOn()
    normals.SetFeatureAngle(55)
    normals.Update()
    mesh = normals.GetOutput()
    assert mesh.GetNumberOfCells() == len(faces)
    point_mesh = vtk.vtkPolyData()
    point_data = vtk.vtkPoints()
    point_data.SetData(numpy_to_vtk(points, deep=True))
    point_mesh.SetPoints(point_data)
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(len(points) + 1, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.arange(len(points), dtype=np.int64), deep=True))
    point_mesh.SetVerts(cells)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetColorModeToDirectScalars()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetAmbient(.42)
    actor.GetProperty().SetDiffuse(.55)
    actor.GetProperty().SetSpecular(.10)
    actor.GetProperty().SetSpecularPower(20)
    actor.GetProperty().SetPointSize(3)
    renderer.AddActor(actor)
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGB()
    capture.ReadFrontBufferOff()
    lower, upper = vertices.min(0), vertices.max(0)
    center = (lower + upper) * .5
    corners = np.array([[x, y, z] for x in [lower[0], upper[0]]
                        for y in [lower[1], upper[1]] for z in [lower[2], upper[2]]])
    radius = max(float(np.linalg.norm(upper - lower) * .5), 1e-3)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetViewUp(0, 0, 1)
    views = [np.array([2.6, -4., 2.2]), np.array([-3.2, 4., 1.8])]
    result = {}
    for kind, poly, labels in [('mesh', mesh, face_labels), ('points', point_mesh, point_labels)]:
        image = Image.new('RGB', (side * 3, 1134), (248, 250, 253))
        draw = ImageDraw.Draw(image)
        draw.text((18, 10), f'{row["index"]:02d}  {row["source_dataset"]} / {row["category"]}',
                  fill=(22, 37, 58), font=font(25))
        subtitle = row.get('display_subtitle', f'Oracle K={row["sampled_part_count"]} independent parts | same 8192 queries | v2 split: {row["v2_split"]}')
        draw.text((18, 45), subtitle,
                  fill=(76, 91, 111), font=font(17))
        titles = row.get('display_titles', ['Dataset GT', 'PartField (448-D)', 'pointseg v2 · step 7000 (16-D)'])
        for c, title in enumerate(titles):
            draw.text((c * side + 15, 78), title, fill=(23, 46, 74), font=font(20))
        mapper.SetInputData(poly)
        if kind == 'mesh':
            mapper.SetScalarModeToUseCellData()
        else:
            mapper.SetScalarModeToUsePointData()
        for view_index, eye in enumerate(views):
            eye = eye / np.linalg.norm(eye)
            right = np.cross(-eye, [0., 0., 1.])
            right /= np.linalg.norm(right)
            up = np.cross(right, -eye)
            half = max(np.abs((corners - center) @ right).max(),
                       np.abs((corners - center) @ up).max())
            camera.SetPosition(*(center + eye * radius * 5))
            camera.SetFocalPoint(*center)
            camera.SetParallelScale(float(half * 1.08))
            camera.SetClippingRange(radius * 2, radius * 9)
            for column, ids in enumerate(labels):
                rgb = numpy_to_vtk(label_colors(ids), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
                (poly.GetCellData() if kind == 'mesh' else poly.GetPointData()).SetScalars(rgb)
                poly.Modified()
                window.Render()
                capture.Modified()
                capture.Update()
                pixels = vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(side, side, 3)
                image.paste(Image.fromarray(np.flipud(pixels).copy()), (column * side, 108 + view_index * side))
        draw = ImageDraw.Draw(image)
        draw.text((16, 1078), 'Exact source parts' if kind == 'mesh' else 'Exact sampled GT labels',
                  fill=(70, 85, 106), font=font(15))
        for i, method in enumerate(['partfield', 'pointseg_v2'], start=1):
            metrics = row[method]
            text = f'ARI {metrics["ari"]:.3f}  |  mIoU {metrics["matched_part_miou"]:.3f}'
            draw.text((i * side + 16, 1078), text, fill=(36, 65, 98), font=font(17))
        footer = 'Matched colors for inspection; mesh colors propagated from shared sampled points.' if kind == 'mesh' else 'Raw shared query-point labels, without mesh propagation or spatial smoothing.'
        draw.text((16, 1106), footer, fill=(91, 107, 125), font=font(14))
        result[kind] = image
    window.Finalize()
    return result


def render_one(job):
    output, row = job
    output = Path(output)
    folder = output / 'objects' / row['key']
    with np.load(output / row['mesh_labels']) as d:
        vertices, faces = d['vertices'], d['faces']
        face_labels = [d['gt_face_parts'], d['partfield_face_parts'], d['v2_face_parts']]
    with np.load(output / row['embeddings']) as d:
        points, gt_ids = d['points'], d['gt_part_ids']
        point_labels = [gt_ids[d['gt_labels']], gt_ids[d['partfield_aligned']], gt_ids[d['v2_aligned']]]
    images = capture_panels(vertices, faces, face_labels, points, point_labels, row)
    images['mesh'].save(folder / 'comparison.png')
    images['points'].save(folder / 'point_comparison.png')
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    for name, face_ids, point_ids in zip(['gt', 'partfield', 'pointseg_v2'], face_labels, point_labels):
        mesh.visual.face_colors = np.column_stack([label_colors(face_ids), np.full(len(faces), 255, np.uint8)])
        mesh.export(folder / f'{name}.glb')
        trimesh.points.PointCloud(points, colors=label_colors(point_ids)).export(folder / f'{name}_points.ply')
    return {**row, 'comparison': f'objects/{row["key"]}/comparison.png',
            'point_comparison': f'objects/{row["key"]}/point_comparison.png'}


def build_reports(output, records):
    means = {method: {metric: float(np.mean([r[method][metric] for r in records]))
                     for metric in ['ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou']}
             for method in ['partfield', 'pointseg_v2']}
    overview_paths = []
    for start in range(0, len(records), 8):
        overview = Image.new('RGB', (1440, 2268), (229, 235, 243))
        for i, row in enumerate(records[start:start + 8]):
            with Image.open(output / row['comparison']) as image:
                panel = image.resize((720, 567), Image.Resampling.LANCZOS)
                overview.paste(panel, ((i % 2) * 720, (i // 2) * 567))
        name = f'overview_{start // 8 + 1:02d}.png'
        overview.save(output / name)
        overview_paths.append(name)
    validation_count = sum(r['v2_split'] == 'validation' for r in records)
    report = dict(objects=len(records), mean_metrics=means,
                  v2_split_counts=dict(train=len(records) - validation_count, validation=validation_count),
                  oracle_k=True, note='Diagnostic comparison on prior selected objects, including training objects; not a held-out benchmark',
                  overview_images=overview_paths, samples=records)
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    fields = ['index', 'asset_id', 'source_dataset', 'category', 'v2_split', 'sampled_part_count']
    fields += [f'{method}_{metric}' for method in ['partfield', 'pointseg_v2']
               for metric in ['ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou']]
    with (output / 'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            values = {key: row[key] for key in fields if key in row}
            for method in ['partfield', 'pointseg_v2']:
                for metric, value in row[method].items():
                    key = f'{method}_{metric}'
                    if key in fields:
                        values[key] = value
            writer.writerow(values)
    cards = []
    for row in records:
        folder = 'objects/' + row['key']
        title = html.escape(f'{row["index"]:02d} · {row["source_dataset"]} · {row["category"]}')
        cards.append(f'<article><h2>{title}</h2><a href="{row["comparison"]}"><img loading="lazy" src="{row["comparison"]}"></a>'
                     f'<p>K={row["sampled_part_count"]} · split={row["v2_split"]} · '
                     f'<a href="{row["point_comparison"]}">原始点云对照</a> · '
                     f'<a href="{folder}/gt.glb">GT GLB</a> · <a href="{folder}/partfield.glb">PartField GLB</a> · '
                     f'<a href="{folder}/pointseg_v2.glb">v2 GLB</a> · <a href="{folder}/metadata.json">元数据</a></p></article>')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>PartField vs pointseg v2 · 32 objects</title>'
    page += '<style>body{margin:28px;background:#edf2f8;color:#193047;font:16px system-ui}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:20px}article{background:white;padding:18px;border-radius:12px}h2{font-size:19px}img{width:100%}a{color:#1b6db0}table{border-collapse:collapse;background:white}td,th{padding:10px 20px;border:1px solid #d4dfe9}</style>'
    page += '<h1>PartField vs pointseg v2 · step 7000 · 32 objects</h1><p>每图从左到右：GT / PartField / pointseg v2；上下是两个固定视角。两模型查询同一批 8192 表面点，采用相同 KMeans 设置。</p>'
    page += f'<p><b>Oracle-K 诊断：</b>K 来自采样点中的 GT 独立部件数；颜色按 GT 最佳匹配，仅辅助查看。包含 {len(records)-validation_count} 个训练集对象与 {validation_count} 个验证集对象，不能当作独立测试集评测。</p>'
    page += '<table><tr><th>方法</th><th>平均 ARI</th><th>平均匹配 mIoU</th></tr>'
    for method in ['partfield', 'pointseg_v2']:
        page += f'<tr><td>{method}</td><td>{means[method]["ari"]:.4f}</td><td>{means[method]["matched_part_miou"]:.4f}</td></tr>'
    page += '</table><p><a href="summary.csv">逐物体 CSV</a> · <a href="protocol.json">完整对比条件</a> · <a href="../index.html">关节运动 GIF</a></p><main>'
    page += ''.join(cards) + '</main></html>'
    (output / 'index.html').write_text(page)
    return {k: v for k, v in report.items() if k != 'samples'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/segmentation_comparison'))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    rows = json.loads((args.output / 'inference_summary.json').read_text())
    if len(rows) != 32 or any(r['status'] != 'success' for r in rows):
        raise RuntimeError('Require successful inference for all 32 selected objects')
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(render_one, (str(args.output), row)) for row in rows]
        for future in as_completed(futures):
            row = future.result()
            records.append(row)
            print('RENDER', len(records), '/32', row['key'], flush=True)
    records.sort(key=lambda r: r['index'])
    report = build_reports(args.output, records)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
