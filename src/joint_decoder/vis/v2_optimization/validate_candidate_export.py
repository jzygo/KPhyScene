#!/usr/bin/env python3
"""Validate a selected adapter/full export on one unlabeled real mesh."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import inference_optimized as optimized
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation import inference as original


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(8)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    decision = json.loads(Path(args.selection).read_text())
    adapter = Path(decision['selected_adapter'])
    if sha256(adapter) != decision['selected_adapter_sha256']:
        raise ValueError('selected adapter differs from the frozen selection decision')
    full = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
    if full['contract'] != optimized.CONTRACT or full.get('variant') != 'baseline':
        raise ValueError('this validation expects the selected original 16D architecture')
    if 'optimizer' in full:
        raise ValueError('full candidate must not contain an optimizer')
    base_path = full['source']['base_checkpoint']
    base = torch.load(base_path, map_location='cpu', mmap=True, weights_only=False)
    keys = [name for name in base['model'] if not name.startswith(optimized.PART_PREFIXES)]
    changed = [name for name in keys if not torch.equal(full['model'][name], base['model'][name])]
    if changed:
        raise ValueError(f'exported candidate changed frozen geometry: {changed}')
    geometry = dict(frozen_geometry_equal=True, geometry_tensors_checked=len(keys),
                    geometry_elements_checked=sum(base['model'][name].numel() for name in keys),
                    geometry_changed_keys=[], method='independent torch.equal check of exported file against step11000')
    del full, base
    gc.collect()
    import trimesh
    mesh = trimesh.load_mesh(args.mesh, process=False, skip_materials=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry() if hasattr(mesh, 'to_geometry') else mesh.dump(concatenate=True)
    predictions, runs = {}, {}
    for name, checkpoint, loader, predictor in [
        ('adapter', adapter, optimized.load_model, optimized.predict_from_mesh),
        ('full', args.checkpoint, optimized.load_model, optimized.predict_from_mesh),
        ('original_inference', args.checkpoint, original.load_model, original.predict_from_mesh),
    ]:
        began = time.monotonic()
        model, config = loader(checkpoint, device=args.device)
        result = predictor(model, config, mesh.vertices, mesh.faces, seed=args.seed)
        if result['embeddings'].shape != (8192, 16) or not np.isfinite(result['embeddings']).all():
            raise ValueError(f'invalid {name} output')
        destination = output / f'{name}_prediction.npz'
        np.savez_compressed(destination, **result)
        predictions[name] = result
        runs[name] = dict(checkpoint=str(checkpoint), output=str(destination),
                          embedding_shape=list(result['embeddings'].shape), finite=True,
                          unit_norm_max_error=float(np.abs(np.linalg.norm(result['embeddings'], axis=1) - 1).max()),
                          seconds=time.monotonic() - began)
        print(name, runs[name], flush=True)
        del model
        gc.collect()
        if torch.device(args.device).type == 'cuda':
            torch.cuda.empty_cache()
    comparisons = {}
    for name in ('full', 'original_inference'):
        a, b = predictions['adapter'], predictions[name]
        comparisons[f'adapter_vs_{name}'] = dict(
            all_output_arrays_exactly_equal=all(np.array_equal(a[key], b[key]) for key in a),
            embeddings_exactly_equal=bool(np.array_equal(a['embeddings'], b['embeddings'])),
            embedding_max_absolute_error=float(np.abs(a['embeddings'] - b['embeddings']).max()),
            points_exactly_equal=bool(np.array_equal(a['points'], b['points'])))
    report = dict(status='passed' if all(row['all_output_arrays_exactly_equal'] for row in comparisons.values()) else 'failed',
                  selection_decision=str(Path(args.selection).resolve()), selected_adapter=str(adapter),
                  selected_adapter_sha256=decision['selected_adapter_sha256'],
                  full_checkpoint=str(Path(args.checkpoint).resolve()), full_checkpoint_sha256=sha256(args.checkpoint),
                  export_bytes=Path(args.checkpoint).stat().st_size, contract=optimized.CONTRACT,
                  mesh=str(Path(args.mesh).resolve()), mesh_sha256=sha256(args.mesh),
                  mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces),
                  seed=args.seed, device=args.device,
                  gpu_name=torch.cuda.get_device_name() if torch.device(args.device).type == 'cuda' else None,
                  physical_gpu=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
                  gt_input=False, clustering=False, training_optimizer_instantiated=False,
                  export_contains_optimizer=False, geometry_verification=geometry,
                  original_inference_strict_load_succeeded=True, runs=runs, comparisons=comparisons)
    (output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], geometry_verification=geometry, comparisons=comparisons)), flush=True)
    if report['status'] != 'passed':
        raise AssertionError('adapter and full/original inference differ')


if __name__ == '__main__':
    main()
