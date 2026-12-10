#!/usr/bin/env python3
"""One GPU worker for disjoint shards of the fixed 256-object comparison."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'v2_optimization'), str(HERE.parents[1])]
import numpy as np
import torch
from evaluate import cluster_embeddings, prototype_probe
from multi_view_trellisv2_common.training_runtime import autocast_context

ROOT = Path('/data/jizy/phys_world_outputs/particulate/compare256_partfield_v2_7000_8000')
CHECKPOINTS = {
    'partfield': HERE.parent / 'PartField/model/model_objaverse.ckpt',
    'v2_7000': Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00007000.pt'),
    'v2_8000': Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00008000.pt'),
}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str))
    temporary.replace(path)


def signature(path):
    info = path.stat()
    return dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def load(method):
    path = CHECKPOINTS[method]
    before = signature(path)
    if method == 'partfield':
        from joint_decoder.partfield_utils import get_partfield_model
        model = get_partfield_model(device='cuda')
        config = None
        description = 'Particulate PartField: 40000 XYZ encoder points, 8192 shared XYZ queries, 448D'
    else:
        from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.model import PartAutoEncoder
        from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.config import load_config
        payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        assert payload['contract'] == 'unified_vecset_part_embedding_v2'
        assert payload['step'] == int(method.split('_')[-1])
        assert 'normal_embed.2.weight' in payload['model']
        config = load_config()
        for section, options in payload['config'].items():
            for key, value in options.items():
                setattr(getattr(config, section), key, value)
        config.validate()
        assert config.data.num_points == 8192
        model = PartAutoEncoder(config.model, config.data.num_points).cuda().eval()
        model.load_state_dict(payload['model'], strict=True)
        model.gradient_checkpointing = False
        del payload
        description = 'updated v2: 8192 shared XYZ points plus source-face normals, 16D'
    assert before == signature(path), f'checkpoint changed during load: {path}'
    return model.eval(), config, dict(checkpoint=str(path), signature=before, description=description)


@torch.no_grad()
def predict(method, model, config, data, metadata):
    torch.manual_seed(int(metadata['fps_seed']))
    points = torch.as_tensor(data['points'], device='cuda')
    if method == 'partfield':
        from joint_decoder.partfield_utils import obtain_partfield_feats
        z = obtain_partfield_feats(model,
            torch.as_tensor(data['encoder_points'], device='cuda')[None], points[None])[0]
    else:
        batch = dict(points=points, normals=torch.as_tensor(data['normals'], device='cuda'))
        with autocast_context(torch.device('cuda'), config.train.precision):
            z = model(batch)['part_embeddings']
    result = z.float().cpu().numpy()
    assert result.ndim == 2 and len(result) == 8192 and np.isfinite(result).all()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--methods', nargs='+', choices=list(CHECKPOINTS), required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--wait-seconds', type=float, default=900.)
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.num_shards
    torch.set_num_threads(2)
    np.random.seed(93)
    torch.manual_seed(93)
    manifest_path = args.root / 'inputs_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    items = manifest['items']
    assert len(items) == 256
    selected = [item for index,item in enumerate(items) if index % args.num_shards == args.shard_index]
    worker_name = '-'.join(args.methods) + f'_shard{args.shard_index}'
    began = time.monotonic()
    print('LOAD', worker_name, 'GPU', os.environ.get('CUDA_VISIBLE_DEVICES'), 'objects',len(selected),flush=True)
    loaded = {method:load(method) for method in args.methods}
    worker = dict(methods=args.methods, shard_index=args.shard_index, num_shards=args.num_shards,
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), objects=len(selected), status='running',
        model_info={method:value[2] for method,value in loaded.items()},
        clustering='oracle K, fixed4096 fit points, seed93, n_init5, max_iter300',
        network_gt_input=False, precision='BF16 network inference; FP32 saved embeddings and clustering')
    write(args.root / 'workers' / (worker_name + '.json'), worker)
    for done,item in enumerate(selected,1):
        path = Path(item['input'])
        wait_began = time.monotonic()
        while not path.exists():
            if time.monotonic() - wait_began > args.wait_seconds:
                raise TimeoutError(f'Input cache not ready: {path}')
            time.sleep(1.)
        with np.load(path, allow_pickle=False) as payload:
            data = {key:payload[key] for key in payload.files}
        metadata = json.loads(str(data['metadata'].item()))
        assert metadata['asset_id'] == item['asset_id']
        metadata.update(index=item['index'], key=item['key'], mesh=item['mesh'])
        for method,(model,config,info) in loaded.items():
            folder = args.root / 'predictions' / method
            record_path = folder / (item['key'] + '.json')
            prediction = folder / (item['key'] + '.npz')
            if record_path.exists() and prediction.exists():
                previous = json.loads(record_path.read_text())
                if previous.get('checkpoint_signature') == info['signature']:
                    print('RESUME',method,item['key'],flush=True)
                    continue
                raise ValueError(f'Existing output checkpoint differs: {record_path}')
            tick = time.monotonic()
            embedding = predict(method, model, config, data, metadata)
            infer_seconds = time.monotonic() - tick
            raw, aligned, metrics = cluster_embeddings(embedding, data['labels'],data['fit_ids'],seed=93,num_threads=2)
            for part,source_part in zip(metrics['per_part'],data['source_part_ids']):
                part['source_part_id'] = int(source_part)
            probe, probe_ids, probe_labels = prototype_probe(embedding, data['labels'])
            folder.mkdir(parents=True, exist_ok=True)
            temporary = Path(str(prediction) + '.tmp.npz')
            np.savez_compressed(temporary,points=data['points'],labels=data['labels'],
                normals=data['normals'],source_part_ids=data['source_part_ids'],fit_ids=data['fit_ids'],
                point_face_indices=data['point_face_indices'],embeddings=embedding,clusters=raw,aligned=aligned,
                probe_query_ids=probe_ids,probe_labels=probe_labels,metadata=np.asarray(json.dumps(metadata)))
            temporary.replace(prediction)
            record = dict(metadata)
            record.update(status='success',method=method,metrics=metrics,prototype_probe=probe,
                prediction=str(prediction),point_count=8192,embedding_dim=embedding.shape[1],
                checkpoint=str(CHECKPOINTS[method]),checkpoint_signature=info['signature'],
                inference_seconds=infer_seconds,seconds=time.monotonic()-tick)
            write(record_path,record)
            print(f"DONE {done}/{len(selected)} index={item['index']} {method} {item['asset_id']} ARI={metrics['ari']:.4f} mIoU={metrics['matched_part_miou']:.4f} infer={infer_seconds:.3f}s total={record['seconds']:.3f}s",flush=True)
    for method in args.methods:
        assert loaded[method][2]['signature'] == signature(CHECKPOINTS[method]), f'checkpoint changed: {method}'
    worker.update(status='complete',elapsed_seconds=time.monotonic()-began)
    write(args.root / 'workers' / (worker_name + '.json'), worker)
    print('COMPLETE',worker_name,worker['elapsed_seconds'],flush=True)


if __name__ == '__main__':
    main()
