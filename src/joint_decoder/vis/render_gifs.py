#!/usr/bin/env python3
"""Render predicted joints together, preserving the predicted kinematic tree."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import html
import json
import math
import multiprocessing
import os
from pathlib import Path

os.environ.setdefault('VTK_DEFAULT_OPENGL_WINDOW', 'vtkEGLRenderWindow')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
os.environ.setdefault('LP_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('EGL_LOG_LEVEL', 'fatal')

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

COLORS = [(38, 132, 220), (240, 137, 44), (44, 170, 115), (217, 83, 104),
          (145, 104, 209), (25, 174, 190), (199, 155, 30), (219, 102, 181),
          (101, 150, 70), (100, 114, 208), (175, 101, 69), (61, 165, 165),
          (191, 126, 203), (137, 168, 36), (237, 113, 79), (75, 118, 145)]


def relevant_parts(data):
    parts = set(map(int, np.unique(data['face_part_ids'])))
    for _ in range(len(data['is_part_revolute'])):
        enlarged = parts | {int(p) for p, c in data['motion_hierarchy'] if int(c) in parts}
        if enlarged == parts:
            break
        parts = enlarged
    return sorted(parts)


def motion_records(data):
    records = []
    for pid in relevant_parts(data):
        for kind, flag, limits in (
            ('revolute', 'is_part_revolute', 'revolute_range'),
            ('prismatic', 'is_part_prismatic', 'prismatic_range'),
        ):
            interval = np.asarray(data[limits][pid], dtype=float)
            if bool(data[flag][pid]) and abs(interval[1] - interval[0]) > 1e-6:
                records.append(dict(part_id=pid, type=kind, range=interval.tolist(),
                                    unit='radian' if kind == 'revolute' else 'normalized_object_unit'))
    return records


def palette_color(pid, data):
    active = bool(data['is_part_revolute'][pid]) or bool(data['is_part_prismatic'][pid])
    return COLORS[pid % len(COLORS)] if active else (160, 171, 184)


def part_transforms(data, phase):
    """Axes are in the zero-pose object frame; D_child = D_parent @ S_child."""
    parts = relevant_parts(data)
    parent = {int(c): int(p) for p, c in data['motion_hierarchy']}
    local = {}
    for pid in parts:
        transform = np.eye(4)
        if bool(data['is_part_revolute'][pid]):
            low, high = data['revolute_range'][pid]
            angle = float(low + phase * (high - low))
            plucker = np.asarray(data['revolute_plucker'][pid], dtype=float)
            norm = np.linalg.norm(plucker[:3])
            if norm > 1e-8:
                axis = plucker[:3] / norm
                # Particulate uses m = axis x point, hence point = m x axis.
                pivot = np.cross(plucker[3:], axis)
                rotation = Rotation.from_rotvec(axis * angle).as_matrix()
                transform[:3, :3] = rotation
                transform[:3, 3] = pivot - rotation @ pivot
        if bool(data['is_part_prismatic'][pid]):
            low, high = data['prismatic_range'][pid]
            offset = float(low + phase * (high - low))
            slide = np.eye(4)
            slide[:3, 3] = np.asarray(data['prismatic_axis'][pid]) * offset
            transform = transform @ slide
        local[pid] = transform
    result, pending = {}, set()

    def visit(pid):
        if pid in result:
            return result[pid]
        if pid in pending:
            raise ValueError('Predicted kinematic graph has a cycle')
        pending.add(pid)
        result[pid] = (visit(parent[pid]) if pid in parent else np.eye(4)) @ local[pid]
        pending.remove(pid)
        return result[pid]

    for pid in parts:
        visit(pid)
    return result


def phases(frame_count):
    # One smooth full cycle: low -> high -> low, with every joint sharing phase.
    return (1 - np.cos(2 * np.pi * np.arange(frame_count) / frame_count)) * .5


def gif_durations(frame_count, fps):
    # GIF stores centiseconds. Alternate durations to preserve the requested FPS.
    ticks = np.rint(np.arange(frame_count + 1) * 100 / fps).astype(int)
    return (np.diff(ticks) * 10).tolist()


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def vtk_polydata(vertices, faces):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(vertices, dtype=np.float32), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(len(faces) + 1, dtype=np.int64) * 3, deep=True),
                  numpy_to_vtkIdTypeArray(np.asarray(faces, dtype=np.int64).ravel(), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def render_one(job):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    output, row, frame_count, fps, size = job
    output = Path(output)
    folder = output / 'objects' / row['key']
    with np.load(folder / 'prediction.npz') as archive:
        data = {k: archive[k] for k in archive.files}
    vertices, faces, labels = data['vertices'], data['faces'], data['face_part_ids']
    present = sorted(map(int, np.unique(labels)))
    cycle = phases(frame_count)
    sequence = [part_transforms(data, float(phase)) for phase in cycle]
    components = motion_records(data)
    control_values = np.array([[m['range'][0] + phase * (m['range'][1] - m['range'][0])
                                for m in components] for phase in cycle])
    all_parts = relevant_parts(data)
    np.savez_compressed(folder / 'motion_controls.npz', phase=cycle,
                        component_part_ids=np.array([m['part_id'] for m in components], dtype=np.int32),
                        component_types=np.array([m['type'] for m in components], dtype='U10'),
                        joint_values=control_values, part_ids=np.array(all_parts, dtype=np.int32),
                        world_transforms=np.array([[state[pid] for pid in all_parts] for state in sequence]))
    vtk.vtkObject.GlobalWarningDisplayOff()
    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(4)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(.96, .973, .985)
    renderer.SetBackground2(1., 1., 1.)
    renderer.GradientBackgroundOn()
    window = vtk.vtkEGLRenderWindow()
    window.SetOffScreenRendering(1)
    height = size - 110
    window.SetSize(size, height)
    window.SetMultiSamples(4)
    window.AddRenderer(renderer)
    actors, parts = {}, {}
    for pid in present:
        own_faces = faces[labels == pid]
        ids, inverse = np.unique(own_faces, return_inverse=True)
        part_vertices = vertices[ids]
        parts[pid] = part_vertices
        poly = vtk_polydata(part_vertices, inverse.reshape(-1, 3))
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.ComputePointNormalsOn()
        normals.SplittingOn()
        normals.SetFeatureAngle(55)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*(np.asarray(palette_color(pid, data)) / 255))
        prop.SetAmbient(.27)
        prop.SetDiffuse(.70)
        prop.SetSpecular(.17)
        prop.SetSpecularPower(25)
        renderer.AddActor(actor)
        actors[pid] = actor

    # Fit a single camera to the union of every pose; never recenter per frame.
    union = []
    for transforms in sequence:
        for pid in present:
            matrix = transforms[pid]
            moved = parts[pid] @ matrix[:3, :3].T + matrix[:3, 3]
            union.extend([moved.min(0), moved.max(0)])
    union = np.asarray(union)
    lower, upper = union.min(0), union.max(0)
    center = (lower + upper) * .5
    corners = np.array([[x, y, z] for x in [lower[0], upper[0]]
                        for y in [lower[1], upper[1]] for z in [lower[2], upper[2]]])
    eye = np.array([2.6, -4., 2.2])
    eye /= np.linalg.norm(eye)
    right = np.cross(-eye, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, -eye)
    projected = corners - center
    half_width = np.abs(projected @ right).max()
    half_height = np.abs(projected @ up).max()
    radius = max(float(np.linalg.norm(upper - lower) * .5), 1e-3)
    distance = radius * 5
    camera = renderer.GetActiveCamera()
    camera.SetPosition(*(center + eye * distance))
    camera.SetFocalPoint(*center)
    camera.SetViewUp(0, 0, 1)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(max(half_height, half_width * height / size) * 1.10)
    camera.SetClippingRange(max(.001, distance - radius * 2), distance + radius * 3)

    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGB()
    capture.ReadFrontBufferOff()
    frames = []
    for index, transforms in enumerate(sequence):
        for pid, actor in actors.items():
            matrix = vtk.vtkMatrix4x4()
            for i in range(4):
                for j in range(4):
                    matrix.SetElement(i, j, float(transforms[pid][i, j]))
            actor.SetUserMatrix(matrix)
        window.Render()
        capture.Modified()
        capture.Update()
        rgb = vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(height, size, 3)
        frame = Image.new('RGB', (size, size), (247, 249, 252))
        frame.paste(Image.fromarray(np.flipud(rgb).copy()), (0, 70))
        draw = ImageDraw.Draw(frame)
        title = f'{row["index"]:02d}  {row["source_dataset"]} / {row["category"]}'
        draw.text((18, 10), title[:60], fill=(25, 39, 60), font=font(21))
        motion_count = row['predicted_motion_components']
        subtitle = f'{row["predicted_parts"]} parts | {row["predicted_revolute"]} revolute + {row["predicted_prismatic"]} prismatic'
        draw.text((18, 40), subtitle, fill=(74, 91, 111), font=font(15))
        # A visible frame counter also prevents GIF encoders from merging adjacent
        # nearly static poses, retaining exact alignment with motion_controls.npz.
        draw.text((size - 73, 42), f'{index + 1:02d}/{frame_count:02d}',
                  fill=(95, 113, 135), font=font(14))
        label = 'All predicted joints move together' if motion_count else 'Model predicts no movable joints'
        draw.text((18, size - 29), label, fill=(50, 66, 86), font=font(15))
        x, y, width = size - 145, size - 23, 125
        draw.line((x, y, x + width, y), fill=(211, 220, 231), width=5)
        phase = float(cycle[index])
        draw.ellipse((x + width * phase - 4, y - 4, x + width * phase + 4, y + 4), fill=(39, 125, 214))
        frames.append(frame)
    window.Finalize()

    (output / 'gifs').mkdir(exist_ok=True)
    (output / 'previews').mkdir(exist_ok=True)
    gif = output / 'gifs' / f'{row["key"]}.gif'
    preview = output / 'previews' / f'{row["key"]}.png'
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=gif_durations(frame_count, fps),
                   loop=0, optimize=False, disposal=2)
    frames[frame_count // 2].save(preview)
    moving = []
    for pid in present:
        a = sequence[0][pid]
        v0 = parts[pid] @ a[:3, :3].T + a[:3, 3]
        maximum = 0.
        for state in sequence:
            b = state[pid]
            v1 = parts[pid] @ b[:3, :3].T + b[:3, 3]
            maximum = max(maximum, float(np.linalg.norm(v1 - v0, axis=1).max()))
        moving.append(dict(part_id=pid, max_vertex_displacement=maximum))
    render_info = dict(gif=str(gif.relative_to(output)), preview=str(preview.relative_to(output)),
                       frames=frame_count, fps=fps, size=[size, size],
                       synchronized_phase='(1 - cos(2*pi*frame/frames))/2',
                       transform_convention='D_child = D_parent @ S_child; all predicted components share phase',
                       renderer='VTK EGL offscreen', part_displacements=moving,
                       motion_controls=f'objects/{row["key"]}/motion_controls.npz',
                       all_movable_components_driven=bool(all(np.ptp(control_values, axis=0) > 1e-6)),
                       gif_bytes=gif.stat().st_size)
    (folder / 'render.json').write_text(json.dumps(render_info, indent=2) + '\n')
    return {**row, **render_info}


def build_overview(output, records, frame_count, fps):
    columns, tile = 8, 256
    rows = math.ceil(len(records) / columns)
    readers = [Image.open(output / row['gif']) for row in records]
    frames = []
    try:
        for index in range(frame_count):
            frame = Image.new('RGB', (columns * tile, rows * tile), (233, 237, 243))
            for i, reader in enumerate(readers):
                reader.seek(min(index, reader.n_frames - 1))
                image = reader.convert('RGB').resize((tile, tile), Image.Resampling.LANCZOS)
                frame.paste(image, ((i % columns) * tile, (i // columns) * tile))
            frames.append(frame)
    finally:
        for reader in readers:
            reader.close()
    frames[frame_count // 2].save(output / 'contact_sheet.png')
    frames[0].save(output / 'overview_all32.gif', save_all=True, append_images=frames[1:],
                   duration=gif_durations(frame_count, fps), loop=0, optimize=False, disposal=2)


def write_gallery(output, records):
    cards = []
    for row in records:
        key, category = html.escape(row['key']), html.escape(str(row['category']))
        asset = html.escape(row['asset_id'])
        cards.append(f'<article><a href="{row["gif"]}"><img src="{row["gif"]}" loading="lazy"></a>'
                     f'<h2>{row["index"]:02d} · {row["source_dataset"]} · {category}</h2>'
                     f'<p>{row["predicted_parts"]} parts · {row["predicted_motion_components"]} predicted motion components</p>'
                     f'<small>{asset}</small><p><a href="objects/{key}/metadata.json">Metadata</a> · '
                     f'<a href="objects/{key}/segmented.glb">Segmented GLB</a></p></article>')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>Particulate · 32 objects</title>'
    page += '<style>body{margin:32px;background:#edf1f6;color:#18293d;font:16px system-ui}h1{margin-bottom:8px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}article{background:white;border-radius:12px;overflow:hidden;padding:16px}img{width:100%;border-radius:8px}h2{font-size:18px}small{overflow-wrap:anywhere;color:#617084}a{color:#2467ac}</style>'
    page += '<h1>Particulate · UnifiedArticulation100K · 32 objects</h1><p>所有预测可动关节同步往返运动；颜色区分部件，灰色表示预测静态部件。预测为静态的样本如实保留。</p>'
    page += '<p><a href="overview_all32.gif">32 物体动态总览</a> · <a href="contact_sheet.png">静态总览</a> · <a href="segmentation_comparison/index.html">PartField / v2 分割对比</a> · <a href="summary.csv">结果表格</a> · <a href="selection.json">抽样记录</a></p><main>'
    page += ''.join(cards) + '</main></html>'
    (output / 'index.html').write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate'))
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    rows = json.loads((args.output / 'inference_summary.json').read_text())
    errors = [r for r in rows if r['status'] != 'success']
    if errors:
        raise RuntimeError(f'{len(errors)} objects failed inference; resolve before rendering.')
    jobs = [(str(args.output), row, args.frames, args.fps, args.size) for row in rows]
    rendered = []
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        future_map = {pool.submit(render_one, job): job[1] for job in jobs}
        for future in as_completed(future_map):
            result = future.result()
            rendered.append(result)
            print(f'RENDER {len(rendered)}/{len(rows)} {result["key"]} motions={result["predicted_motion_components"]}', flush=True)
    rendered.sort(key=lambda r: r['index'])
    (args.output / 'summary.json').write_text(json.dumps(rendered, ensure_ascii=False, indent=2) + '\n')
    fields = ['index', 'asset_id', 'source_dataset', 'category', 'predicted_parts',
              'predicted_revolute', 'predicted_prismatic', 'predicted_motion_components',
              'num_points', 'original_faces', 'input_faces', 'inference_seconds', 'gif']
    with (args.output / 'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rendered)
    print('Building synchronized overview...', flush=True)
    build_overview(args.output, rendered, args.frames, args.fps)
    write_gallery(args.output, rendered)
    print('DONE', len(rendered), 'GIFs + overview + gallery', flush=True)


if __name__ == '__main__':
    main()
