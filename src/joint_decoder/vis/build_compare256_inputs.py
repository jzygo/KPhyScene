#!/usr/bin/env python3
"""Recover exact fixed validation inputs, source-face normals and shared meshes."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = ['/home/jizy/project/phys_world/project/src',
                '/home/jizy/project/phys_world/joint_data/unify_form']
import numpy as np
from scipy.spatial import cKDTree


def write_json(path, payload):
    path = Path(path)
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    temp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def build_one(job):
    from cached_motion import CachedMotion
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.sampling import sample_surface, surface_normals
    item, dataset = job
    started = time.monotonic()
    try:
        with np.load(item['source_cache'], allow_pickle=False) as cached:
            points = cached['points']
            labels = cached['labels']
            source_ids = cached['source_part_ids']
            vertices = cached['norm_vertices']
            metadata = json.loads(str(cached['metadata'].item()))
        geometry = CachedMotion(Path(dataset) / metadata['annotation']).load_mesh()
        faces = np.asarray(geometry['f'], dtype=np.int32)
        face_parts = np.asarray(geometry['vp'])[faces[:,0]].astype(np.int32)
        assert len(geometry['v']) == len(vertices)
        sampled, face_ids = sample_surface(vertices, faces, 8192,
                                           np.random.default_rng(metadata['sample_seed']))
        assert np.array_equal(sampled, points), 'Reconstructed sampled XYZ differs from frozen cache'
        actual_ids, actual_labels = np.unique(face_parts[face_ids], return_inverse=True)
        assert np.array_equal(source_ids, actual_ids), 'Source part IDs differ'
        assert np.array_equal(labels, actual_labels), 'GT labels differ'
        normals = surface_normals(vertices, faces, face_ids)
        normal_error = float(np.max(np.abs(np.linalg.norm(normals,axis=1)-1)))
        assert np.isfinite(normals).all() and normal_error < 2e-6
        encoder_seed = int(metadata['sample_seed']) + 10000
        encoder_points, _ = sample_surface(vertices, faces, 40000,
                                           np.random.default_rng(encoder_seed))
        fit_ids = np.random.default_rng(93).choice(len(points),4096,replace=False)
        metadata.update(index=item['index'], source_cache=item['source_cache'],
                        encoder_sample_seed=encoder_seed, encoder_point_count=40000,
                        normals='unit source-face normals in the saved local XYZ frame',
                        reconstruction_xyz_equal=True, reconstruction_labels_equal=True,
                        reconstruction_source_part_ids_equal=True,
                        mesh=str(item['mesh']))
        atomic_npz(item['input'], points=points, normals=normals, labels=labels,
                   source_part_ids=source_ids, point_face_indices=face_ids.astype(np.int32),
                   fit_ids=fit_ids.astype(np.int32), encoder_points=encoder_points,
                   metadata=np.asarray(json.dumps(metadata,ensure_ascii=False)))
        centers = vertices[faces].mean(axis=1)
        nearest = cKDTree(points).query(centers,workers=1)[1].astype(np.int32)
        atomic_npz(item['mesh'], vertices=vertices, faces=faces, gt_face_parts=face_parts,
                   nearest_query_point=nearest, metadata=np.asarray(json.dumps(metadata,ensure_ascii=False)))
        return dict(**item,status='success',vertices=len(vertices),faces=len(faces),
                    parts=len(source_ids),normal_max_unit_error=normal_error,
                    points_reconstructed_exact=True,labels_reconstructed_exact=True,
                    source_ids_reconstructed_exact=True,
                    seconds=round(time.monotonic()-started,3))
    except Exception as error:
        return dict(**item,status='error',error=str(error),traceback=traceback.format_exc(),
                    seconds=round(time.monotonic()-started,3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('/data/jizy/phys_world_outputs/particulate/v2_optimization/data/final_confirm_manifest.json'))
    parser.add_argument('--output',type=Path,default=Path('/data/jizy/phys_world_outputs/particulate/compare256_partfield_v2_7000_8000'))
    parser.add_argument('--dataset',type=Path,default=Path('/data2/jizy/phys_world_data_2/joint_data/UnifiedArticulation100K'))
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ('inputs','meshes'):
        (args.output/name).mkdir(exist_ok=True)
    selected=json.loads(args.manifest.read_text())['confirm']
    assert len(selected)==256 and len(set(selected))==256
    items=[]
    for index,source in enumerate(selected,1):
        with np.load(source,allow_pickle=False) as data:
            metadata=json.loads(str(data['metadata'].item()))
        assert metadata['split']=='validation'
        key=metadata['key']
        items.append(dict(index=index,key=key,asset_id=metadata['asset_id'],source=metadata['source'],
                          split=metadata['split'],fps_seed=metadata['fps_seed'],sample_seed=metadata['sample_seed'],
                          input=str(args.output/'inputs'/(key+'.npz')),
                          mesh=str(args.output/'meshes'/(key+'.npz')),source_cache=str(source),status='planned'))
    assert len({i['asset_id'] for i in items})==256
    payload=dict(status='building',objects=256,items=items,
                 source_manifest=str(args.manifest),source_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                 dataset=str(args.dataset),protocol='same ordered confirm256; exact historical8192 XYZ/GT; source-face normals; independent40000 PF encoder points; fixed4096 fit points rng93',
                 workers=args.workers,completed=0,failures=0)
    path=args.output/'inputs_manifest.json'
    write_json(path,payload)
    started=time.monotonic()
    # Remove planned status before build_one adds its terminal status.
    jobs=[({k:v for k,v in item.items() if k!='status'},str(args.dataset)) for item in items]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(build_one,job):job[0]['index'] for job in jobs}
        for future in as_completed(futures):
            result=future.result()
            payload['items'][result['index']-1]=result
            payload['completed']+=1
            payload['failures']+=int(result['status']!='success')
            write_json(path,payload)
            print('CACHE',payload['completed'],'/256',result['index'],result['key'],result['status'],result['seconds'],flush=True)
            if result['status']!='success':print(result['traceback'],flush=True)
    payload['status']='complete' if payload['failures']==0 else 'failed'
    payload['seconds']=round(time.monotonic()-started,3)
    write_json(path,payload)
    print('DONE',payload['status'],payload['seconds'],flush=True)
    if payload['failures']:raise RuntimeError(f"{payload['failures']} fixed objects failed; none replaced")


if __name__=='__main__':main()
