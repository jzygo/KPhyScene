#!/usr/bin/env python3
"""Reproducible mesh-only Particulate inference on UnifiedArticulation100K."""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

DECODER = Path(__file__).resolve().parents[1]
REPO = DECODER.parents[2] / 'checkpoints/Particulate'
DEFAULT_DATA = Path('/data2/jizy/phys_world_data_2/joint_data/UnifiedArticulation100K')
DEFAULT_OUTPUT = Path('/data/jizy/phys_world_outputs/particulate')
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '3')
os.environ.setdefault('OMP_NUM_THREADS', '8')
sys.path.insert(0, str(DECODER.parent))

import numpy as np
import trimesh
from joint_decoder.particulate.unified_data import SOURCE_UP_AXES, source_rotation


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def select_objects(root, output, count, seed):
    path = output / 'selection.json'
    if path.exists():
        selection = json.loads(path.read_text())
        if selection['seed'] != seed or len(selection['objects']) != count:
            raise ValueError('Existing selection differs; use another output directory.')
        if any(row['source_dataset'] == 'ia' for row in selection['objects']):
            raise ValueError('Existing selection includes excluded ia objects; use another output directory.')
        return selection
    groups = collections.defaultdict(list)
    manifest = root / 'manifest.jsonl'
    for line in manifest.open():
        row = json.loads(line)
        if (row['source_dataset'] in SOURCE_UP_AXES
                and row.get('usable', row['status'] == 'ready') and row.get('motion_components', 0) > 0):
            groups[row['source_dataset']].append(row)
    rng = random.Random(seed)
    sources = sorted(groups)
    quota = {s: count // len(sources) + (i < count % len(sources))
             for i, s in enumerate(sources)}
    sampled = {}
    for source in sources:
        rows = sorted(groups[source], key=lambda r: r['asset_id'])
        sampled[source] = rng.sample(rows, quota[source])
    objects = []
    # Interleave sources in the overview instead of making a block per source.
    for i in range(max(quota.values())):
        for source in sources:
            if i >= len(sampled[source]):
                continue
            row = dict(sampled[source][i])
            doc = json.loads((root / row['annotation']).read_bytes())
            index = len(objects) + 1
            row.update(index=index,
                       key=f'{index:02d}_{source}_{hashlib.sha1(row["asset_id"].encode()).hexdigest()[:10]}',
                       category=doc.get('object_semantics', {}).get('category') or source)
            objects.append(row)
    selection = dict(seed=seed, method='stratified random sampling without replacement by source',
                     eligibility='usable (or ready), motion_components > 0, excluding ia; no filtering by predictions',
                     dataset_root=str(root), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     eligible_by_source={s: len(groups[s]) for s in sources},
                     source_quota=quota, objects=objects)
    write_json(path, selection)
    return selection


def orient_mesh(mesh, annotation, source):
    up = SOURCE_UP_AXES[source]
    basis = 'delivered object_zero source convention, matching stage2'
    rotation = source_rotation(source)
    mesh.vertices = np.asarray(mesh.vertices) @ rotation.T
    return dict(source_up_axis=up, basis=basis, rotation_to_z_up=rotation.tolist(),
                source_to_object_reapplied=False)


def simplify_mesh(mesh, max_faces):
    if max_faces <= 0 or len(mesh.faces) <= max_faces:
        return mesh
    # Geometric decimation only. Dataset part IDs and joints are never model inputs.
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(mesh.vertices, dtype=np.float64), deep=True))
    cells = vtk.vtkCellArray()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(len(faces) + 1, dtype=np.int64) * 3, deep=True),
                  numpy_to_vtkIdTypeArray(faces.ravel(), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    decimate = vtk.vtkQuadricDecimation()
    decimate.SetInputData(poly)
    decimate.SetTargetReduction(1 - max_faces / len(faces))
    decimate.VolumePreservationOn()
    decimate.Update()
    result = decimate.GetOutput()
    vertices = vtk_to_numpy(result.GetPoints().GetData()).copy()
    triangles = vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    if not len(triangles):
        raise ValueError('Decimation produced an empty mesh')
    return trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)


def infer_objects(args, selection):
    import torch
    from omegaconf import OmegaConf

    sys.path.insert(0, str(REPO))
    import infer as upstream
    from particulate.postprocessing_utils import find_part_ids_for_faces
    from render_gifs import palette_color, motion_records

    sys.path.insert(0, '/home/jizy/project/phys_world/joint_data/unify_form')
    from cached_motion import CachedMotion

    os.chdir(REPO)
    torch.set_num_threads(8)
    cfg = OmegaConf.load(REPO / 'configs/particulate-B.yaml')
    cfg.pop('model_size', None)
    model = upstream.PAT_B(**cfg).eval()
    model.load_state_dict(torch.load(REPO / 'checkpoints/model.pt', map_location='cpu', weights_only=True))
    model.cuda()
    print('Loading PartField once for the batch...', flush=True)
    partfield = upstream.get_partfield_model(device='cuda')
    upstream.get_partfield_model = lambda device='cuda': partfield
    torch.cuda.empty_cache()

    records = []
    for row in selection['objects']:
        folder = args.output / 'objects' / row['key']
        folder.mkdir(parents=True, exist_ok=True)
        metadata_path = folder / 'metadata.json'
        if metadata_path.exists() and (folder / 'prediction.npz').exists():
            cached = json.loads(metadata_path.read_text())
            if cached.get('status') == 'success':
                records.append(cached)
                print(f'RESUME {row["index"]:02d} {row["asset_id"]}', flush=True)
                continue
        started = time.monotonic()
        print(f'INFER {row["index"]:02d}/{len(selection["objects"])} {row["asset_id"]}', flush=True)
        record = dict(row)
        try:
            random.seed(args.seed + row['index'])
            np.random.seed(args.seed + row['index'])
            torch.manual_seed(args.seed + row['index'])
            annotation = args.dataset / row['annotation']
            # The unified loader assembles the delivered static geometry at q=0.
            # Its vertex ownership and all ground-truth motion fields are discarded.
            assembly = CachedMotion(annotation).load_mesh()
            mesh = trimesh.Trimesh(vertices=assembly['v'], faces=assembly['f'], process=False)
            del assembly
            valid = np.isfinite(mesh.vertices[mesh.faces]).all(axis=(1, 2)) & (mesh.area_faces > 1e-14)
            mesh.update_faces(valid)
            mesh.remove_unreferenced_vertices()
            if not len(mesh.faces):
                raise ValueError('No valid input faces')
            record['original_vertices'] = len(mesh.vertices)
            record['original_faces'] = len(mesh.faces)
            record['orientation'] = orient_mesh(mesh, annotation, row['source_dataset'])
            mesh = simplify_mesh(mesh, args.max_faces)
            points = args.num_points
            for trial in range(3):
                try:
                    with torch.no_grad():
                        outputs, face_indices, normalized_mesh = upstream.predict_mesh(
                            mesh, 'Z', model, points, args.min_part_confidence)
                    break
                except torch.cuda.OutOfMemoryError:
                    if trial == 2:
                        raise
                    points //= 2
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f'  CUDA OOM: retry with {points} points', flush=True)
            result = outputs[0]
            face_part_ids = find_part_ids_for_faces(
                normalized_mesh, result['part_ids'], face_indices, strict=False)
            present = np.unique(face_part_ids)
            arrays = {k: np.asarray(result[k]) for k in (
                'motion_hierarchy', 'is_part_revolute', 'is_part_prismatic',
                'revolute_plucker', 'revolute_range', 'prismatic_axis', 'prismatic_range')}
            arrays['motion_hierarchy'] = arrays['motion_hierarchy'].astype(np.int32).reshape(-1, 2)
            arrays.update(vertices=np.asarray(normalized_mesh.vertices, dtype=np.float32),
                          faces=np.asarray(normalized_mesh.faces, dtype=np.int32),
                          face_part_ids=face_part_ids.astype(np.int32),
                          sampled_part_ids=np.asarray(result['part_ids'], dtype=np.int32),
                          sampled_face_indices=face_indices.astype(np.int32))
            for name, array in arrays.items():
                if not np.isfinite(array).all():
                    raise ValueError(f'Nonfinite prediction field: {name}')
            np.savez_compressed(folder / 'prediction.npz', **arrays)
            normalized_mesh.visual.face_colors = np.array(
                [(*palette_color(int(pid), arrays), 255) for pid in face_part_ids], dtype=np.uint8)
            normalized_mesh.export(folder / 'segmented.glb')
            motions = motion_records(arrays)
            record.update(status='success', num_points=points, input_faces=len(normalized_mesh.faces),
                          input_vertices=len(normalized_mesh.vertices), predicted_parts=len(present),
                          visible_part_ids=present.tolist(), predicted_motion_components=len(motions),
                          predicted_revolute=sum(m['type'] == 'revolute' for m in motions),
                          predicted_prismatic=sum(m['type'] == 'prismatic' for m in motions),
                          motions=motions, strict_postprocessing=False,
                          inference_seconds=round(time.monotonic() - started, 3),
                          prediction=f'objects/{row["key"]}/prediction.npz',
                          segmented_glb=f'objects/{row["key"]}/segmented.glb')
            print(f'  OK parts={len(present)} motions={len(motions)} time={record["inference_seconds"]}s', flush=True)
            del mesh, normalized_mesh, outputs, arrays
        except Exception as exc:
            record.update(status='error', error=str(exc), traceback=traceback.format_exc())
            print(record['traceback'], flush=True)
        write_json(metadata_path, record)
        records.append(record)
        write_json(args.output / 'inference_summary.json', records)
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.output / 'inference_summary.json', records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-points', type=int, default=16384)
    parser.add_argument('--max-faces', type=int, default=60000)
    parser.add_argument('--min-part-confidence', type=float, default=0.)
    parser.add_argument('--stage', choices=['infer', 'render', 'all'], default='all')
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--render-workers', type=int, default=2)
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = select_objects(args.dataset, args.output, args.count, args.seed)
    if args.stage in ('infer', 'all'):
        infer_objects(args, selection)
    if args.stage in ('render', 'all'):
        # Separate subprocesses avoid inheriting the inference CUDA context.
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).with_name('render_gifs.py')),
                        '--output', str(args.output), '--frames', str(args.frames),
                        '--fps', str(args.fps), '--size', str(args.size),
                        '--workers', str(args.render_workers)], check=True)


if __name__ == '__main__':
    main()
