#!/usr/bin/env python3
"""Render 256 fixed objects into 32 pages, eight objects per page, on CPUs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
import zlib

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np
from PIL import Image, ImageDraw
from render_updated_comparison import (build_library, font, palette, projection,
                                       rasterize, screen_coordinates)

METHODS = ('partfield', 'v2_7000', 'v2_8000')
TITLES = ('GT', 'PartField', 'v2 7000', 'v2 8000')
VIEWS = ((35., 25.), (215., 25.))


def resolve(path, root):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def write_json(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def draw_fit(draw, text, x, y, max_width, size=23, color='#17212b'):
    chosen = font(size)
    while draw.textbbox((0, 0), text, font=chosen)[2] > max_width and size > 14:
        size -= 1
        chosen = font(size)
    draw.text((x, y), text, fill=color, font=chosen)


def render_row(job):
    root, item, side = job
    started = time.monotonic()
    root = Path(root)
    key, index = item['key'], int(item['index'])
    with np.load(resolve(item['input'], root), allow_pickle=False) as source:
        points = source['points']
        gt = source['labels']
        source_ids = source['source_part_ids']
        fit_ids = source['fit_ids']
        metadata = json.loads(str(source['metadata'].item()))
    all_labels, records = [gt], {}
    for method in METHODS:
        directory = root / 'predictions' / method
        record = json.loads((directory / (key + '.json')).read_text())
        if record.get('status', 'success') != 'success':
            raise ValueError(f'{key} {method}: prediction did not succeed')
        with np.load(directory / (key + '.npz'), allow_pickle=False) as prediction:
            for label, expected in [('points', points), ('labels', gt), ('fit_ids', fit_ids)]:
                if not np.array_equal(prediction[label], expected):
                    raise ValueError(f'{key} {method}: {label} differs')
            if not np.array_equal(prediction['source_part_ids'], source_ids):
                raise ValueError(f'{key} {method}: source part IDs differ')
            labels = prediction['aligned'].astype(np.int32)
            if labels.shape != gt.shape or labels.min() < 0 or labels.max() >= len(source_ids):
                raise ValueError(f'{key} {method}: invalid matched part labels')
            all_labels.append(labels)
        records[method] = record
    with np.load(resolve(item['mesh'], root), allow_pickle=False) as mesh:
        vertices = mesh['vertices'].astype(np.float64)
        faces = mesh['faces'].astype(np.int32)
        face_gt = mesh['gt_face_parts']
        nearest = mesh['nearest_query_point'].astype(np.int32)
    if nearest.shape != (len(faces),) or nearest.min() < 0 or nearest.max() >= len(points):
        raise ValueError(f'{key}: invalid nearest-query mapping')
    part_ids = np.unique(face_gt)
    colors = palette(len(part_ids))
    face_color_indices = np.searchsorted(part_ids, face_gt)
    sample_color_indices = np.searchsorted(part_ids, source_ids)
    if not np.array_equal(part_ids[sample_color_indices], source_ids):
        raise ValueError(f'{key}: sampled source part absent from mesh')
    face_colors = [colors[face_color_indices]]
    face_colors.extend(colors[sample_color_indices[labels[nearest]]] for labels in all_labels[1:])
    projections = [projection(vertices, *view) for view in VIEWS]
    centers = [(xyz[:, :2].min(0) + xyz[:, :2].max(0)) * .5 for xyz, _ in projections]
    extent = max(max(np.ptp(xyz[:, :2], axis=0)) for xyz, _ in projections) * .55
    extent = max(extent, 1e-5)
    normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                       vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    width, top = side * 8, 84
    image = Image.new('RGB', (width, side + top + 12), '#f5f7fa')
    draw = ImageDraw.Draw(image)
    asset = item.get('asset_id', metadata['asset_id'])
    source_name = item.get('source', metadata.get('source', 'unknown'))
    draw_fit(draw, f'{index:03d}  {asset}   |   {source_name}   |   K={len(source_ids)}',
             15, 10, width - 30, size=25)
    for column, title in enumerate(TITLES):
        text = 'GT: exact mesh part labels' if column == 0 else (
            f'ARI {records[METHODS[column - 1]]["metrics"]["ari"]:.3f}   '
            f'mIoU {records[METHODS[column - 1]]["metrics"]["matched_part_miou"]:.3f}')
        draw.text((column * side * 2 + 15, 48), text, fill='#294c69', font=font(22))
    for view_index, (xyz, camera) in enumerate(projections):
        # Compute one complete-mesh visibility map, shared by all methods.
        scale = 2
        screen = screen_coordinates(xyz, centers[view_index], extent, side * scale)
        visible = rasterize(screen, faces, side * scale)
        mask = visible >= 0
        visible_faces = visible[mask]
        light = camera + np.asarray([.3, .1, .4])
        light /= np.linalg.norm(light)
        shade = .66 + .34 * np.abs(normals @ light)
        for column in range(4):
            pixels = np.full((side * scale, side * scale, 3), 255, dtype=np.uint8)
            pixels[mask] = np.rint(face_colors[column][visible_faces] * shade[visible_faces, None]).astype(np.uint8)
            panel = Image.fromarray(pixels).resize((side, side), Image.Resampling.LANCZOS)
            ImageDraw.Draw(panel).rectangle((0, 0, side - 1, side - 1), outline='#dce3e8')
            image.paste(panel, (column * side * 2 + view_index * side, top))
    relative = f'object_rows/{index:03d}_{key}.png'
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(destination) + '.tmp')
    image.save(temporary, format='PNG')
    temporary.replace(destination)
    result = dict(index=index, key=key, asset_id=asset, source=source_name,
                  k=len(source_ids), vertices=len(vertices), faces=len(faces),
                  image=relative, metrics={method: records[method]['metrics'] for method in METHODS},
                  seconds=time.monotonic() - started,
                  same_xyz_labels_fit_ids_verified=True)
    write_json(destination.with_suffix('.json'), result)
    return result


def make_pages(root, rows, side, per_page=8):
    root = Path(root)
    (root / 'pages').mkdir(exist_ok=True)
    page_records = []
    width, header, footer = side * 8, 112, 55
    row_height = side + 96
    for start in range(0, len(rows), per_page):
        group = rows[start:start + per_page]
        page_index = start // per_page + 1
        page = Image.new('RGB', (width, header + row_height * len(group) + footer), '#e9eff4')
        draw = ImageDraw.Draw(page)
        draw.text((16, 12), f'Part segmentation | page {page_index:02d}/{math.ceil(len(rows)/per_page):02d} | '
                  f'objects {start+1:03d}-{start+len(group):03d} / {len(rows)}', fill='#17212b', font=font(28))
        for column, title in enumerate(TITLES):
            draw.text((column * side * 2 + 18, 62), title + '  |  two fixed views', fill='#294c69', font=font(27))
        for offset, row in enumerate(group):
            with Image.open(root / row['image']) as strip:
                if strip.size != (width, row_height):
                    raise ValueError(f'Unexpected strip size {strip.size}')
                page.paste(strip, (0, header + offset * row_height))
        draw.text((16, page.height - 39),
                  'Same 8192 query points and oracle K. Full mesh; prediction colors transferred by nearest query point. No mesh simplification.',
                  fill='#536a79', font=font(20))
        relative = f'pages/page_{page_index:02d}.png'
        page.save(root / relative)
        page_records.append(dict(page=page_index, image=relative, width=width, height=page.height,
                                 objects=[row['asset_id'] for row in group], indices=[row['index'] for row in group]))
        print('PAGE', page_index, start + 1, start + len(group), flush=True)
    return page_records


def make_pdf(root, pages, dpi=160):
    """Embed each complete RGB page losslessly; no external PDF dependency."""
    root = Path(root)
    destination = root / 'comparison_256.pdf'
    temporary = Path(str(destination) + '.tmp')
    object_count = 2 + 3 * len(pages)
    offsets = [0] * (object_count + 1)
    with temporary.open('wb') as stream:
        stream.write(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')

        def obj(index, body):
            offsets[index] = stream.tell()
            stream.write(f'{index} 0 obj\n'.encode())
            stream.write(body)
            stream.write(b'\nendobj\n')

        obj(1, b'<< /Type /Catalog /Pages 2 0 R >>')
        children = ' '.join(f'{3 + 3 * index} 0 R' for index in range(len(pages)))
        obj(2, f'<< /Type /Pages /Count {len(pages)} /Kids [{children}] >>'.encode())
        for index, page in enumerate(pages):
            page_id, image_id, content_id = 3 + 3 * index, 4 + 3 * index, 5 + 3 * index
            with Image.open(root / page['image']) as original:
                original = original.convert('RGB')
                width, height = original.size
                compressed = zlib.compress(original.tobytes(), level=6)
            width_pt, height_pt = width * 72 / dpi, height * 72 / dpi
            obj(page_id, (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.4f} {height_pt:.4f}] '
                          f'/Resources << /XObject << /Im0 {image_id} 0 R >> >> /Contents {content_id} 0 R >>').encode())
            obj(image_id, (f'<< /Type /XObject /Subtype /Image /Width {width} /Height {height} '
                           f'/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode '
                           f'/Length {len(compressed)} >>\nstream\n').encode() + compressed + b'\nendstream')
            content = f'q {width_pt:.4f} 0 0 {height_pt:.4f} 0 0 cm /Im0 Do Q\n'.encode()
            obj(content_id, f'<< /Length {len(content)} >>\nstream\n'.encode() + content + b'endstream')
        xref = stream.tell()
        stream.write(f'xref\n0 {object_count + 1}\n0000000000 65535 f \n'.encode())
        for offset in offsets[1:]:
            stream.write(f'{offset:010d} 00000 n \n'.encode())
        stream.write((f'trailer\n<< /Size {object_count + 1} /Root 1 0 R >>\n'
                      f'startxref\n{xref}\n%%EOF\n').encode())
    temporary.replace(destination)
    return dict(path=str(destination), pages=len(pages), image_encoding='lossless RGB FlateDecode',
                bytes=destination.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/compare256_partfield_v2_7000_8000'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--side', type=int, default=400)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--only-indices', type=int, nargs='*')
    parser.add_argument('--rows-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.root / 'inputs_manifest.json').read_text())
    items = manifest['items']
    if args.only_indices:
        selected = set(args.only_indices)
        items = [item for item in items if int(item['index']) in selected]
    build_library()
    rows, jobs = [], []
    for item in items:
        path = args.root / 'object_rows' / f'{int(item["index"]):03d}_{item["key"]}.json'
        if args.resume and path.exists() and path.with_suffix('.png').exists():
            rows.append(json.loads(path.read_text()))
        else:
            jobs.append((str(args.root), item, args.side))
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = {pool.submit(render_row, job): job[1] for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print('RENDER', len(rows), '/', len(items), row['index'], row['asset_id'], round(row['seconds'], 2), flush=True)
    rows.sort(key=lambda row: row['index'])
    if args.rows_only:
        return
    if len(rows) != 256 or [row['index'] for row in rows] != list(range(1, 257)):
        raise ValueError('Pages require all 256 objects in the original order; use --rows-only for a partial render')
    pages = make_pages(args.root, rows, args.side)
    pdf = make_pdf(args.root, pages)
    report = dict(objects=len(rows), per_page=8, page_count=len(pages), methods=list(METHODS),
                  gt_column=True, views=VIEWS, same_xyz_labels_fit_ids_verified=True,
                  renderer='shared CPU full-triangle z-buffer, 2x supersampling; no GPU; no mesh simplification',
                  prediction_to_mesh='nearest query point to each triangle center; GT face labels remain exact',
                  rows=rows, pages=pages, pdf=pdf)
    write_json(args.root / 'pages_manifest.json', report)
    print('DONE', len(pages), 'pages', flush=True)


if __name__ == '__main__':
    main()
