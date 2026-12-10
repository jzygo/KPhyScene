#!/usr/bin/env python3
"""Deterministic, split-safe CPU mesh cache for short v2 experiments."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
sys.path[:0] = ['/home/jizy/project/phys_world/project/src',
                '/home/jizy/project/phys_world/joint_data/unify_form']
import numpy as np

DEFAULT_DATASET = Path('/data2/jizy/phys_world_data_2/joint_data/UnifiedArticulation100K')
DEFAULT_OUTPUT = Path('/data/jizy/phys_world_outputs/particulate/v2_optimization/data')
SOURCES = ('Compat200', 'PartNeXt', 'cached', 'hy3d', 'physxnet')


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def asset_validation_split(asset_id, fraction=.1, seed=93):
    """Byte-for-byte split rule in multi_view_trellisv2_common.art_dataset."""
    value = hashlib.sha256(f'{seed}:{asset_id}'.encode()).digest()
    return int.from_bytes(value[:8], 'big') / 2 ** 64 < fraction


def _object_seed(seed, asset_id):
    return int.from_bytes(hashlib.sha256(f'{seed}:{asset_id}'.encode()).digest()[:4], 'big') % (2 ** 31)


def _build_one(job):
    """No GPU libraries/model imports; one independently reproducible object."""
    dataset, output, row, split, seed = job
    from cached_motion import CachedMotion
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.augmentation import normalize_mesh
    from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.sampling import sample_surface
    source, asset = row['source_dataset'], row['asset_id']
    key = source + '_' + hashlib.sha256(asset.encode()).hexdigest()[:14]
    path = Path(output) / split / (key + '.npz')
    metadata = dict(asset_id=asset, source=source, source_dataset=source, split=split, key=key,
                    annotation=row['annotation'], annotation_parts=row['parts'],
                    motion_components=row.get('motion_components', 0),
                    moving=bool(row.get('motion_components', 0)),
                    fps_seed=_object_seed(seed + 1, asset), sample_seed=_object_seed(seed, asset),
                    split_seed=93, validation_fraction=.1,
                    coordinates='original unified mesh frame, AABB center, max vertex radius1')
    started = time.monotonic()
    try:
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                old_meta = json.loads(str(cached['metadata'].item()))
                if (old_meta['asset_id'] != asset or old_meta.get('sample_seed') != metadata['sample_seed']
                        or 'norm_vertices' not in cached or len(np.unique(cached['labels'])) < 2):
                    raise ValueError('existing cache protocol does not match')
                metadata = old_meta
            return dict(status='success', path=str(path), resumed=True, **metadata)
        geometry = CachedMotion(Path(dataset) / row['annotation']).load_mesh()
        vertices, faces, vertex_parts = geometry['v'], geometry['f'], geometry['vp']
        normalized, frame = normalize_mesh(vertices, bound=1.)
        # Vertices of each triangle come from the same source part; preserve
        # these independent part IDs even when multiple parts share a rigid body.
        face_parts = vertex_parts[faces[:, 0]]
        points, face_ids = sample_surface(normalized, faces, 8192,
                                         np.random.default_rng(metadata['sample_seed']))
        original_part_ids, labels = np.unique(face_parts[face_ids], return_inverse=True)
        if len(original_part_ids) < 2:
            raise ValueError('fewer than two independent GT parts in fixed surface sample')
        metadata.update(sampled_parts=len(original_part_ids), vertices=len(normalized), faces=len(faces),
                        frame=frame, seconds=round(time.monotonic() - started, 3))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, points=points, labels=labels.astype(np.int32),
                            source_part_ids=original_part_ids.astype(np.int32),
                            norm_vertices=normalized,
                            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)))
        temporary.replace(path)
        return dict(status='success', path=str(path), **metadata)
    except Exception as error:
        return dict(status='rejected', error=str(error), traceback=traceback.format_exc(), **metadata)


def _source_quotas(count):
    return {source: count // len(SOURCES) + int(index < count % len(SOURCES))
            for index, source in enumerate(SOURCES)}


def _targets(count):
    targets, previous, cumulative = {}, 0, 0
    for source, quota in _source_quotas(count).items():
        cumulative += quota
        moving = round(cumulative * .8) - previous
        previous += moving
        targets[source, True] = moving
        targets[source, False] = quota - moving
    return targets


def _diagnostics(output, existing):
    records = []
    selection_path = existing / 'selection.json'
    if not selection_path.exists():
        return records
    selection = json.loads(selection_path.read_text())
    for row in selection['objects']:
        path = existing / 'segmentation_comparison' / 'objects' / row['key'] / 'embeddings.npz'
        if not path.exists():
            continue
        target = output / 'diagnostic32' / (row['key'] + '.npz')
        split = 'validation' if asset_validation_split(row['asset_id']) else 'train'
        metadata = dict(asset_id=row['asset_id'], source=row['source_dataset'],
                        source_dataset=row['source_dataset'], split=split, key=row['key'],
                        fps_seed=42 + row['index'], annotation=row['annotation'],
                        index=row['index'], category=row.get('category'),
                        moving=bool(row.get('motion_components', 0)),
                        motion_components=row.get('motion_components', 0),
                        source_cache=str(path), diagnostic_only=True,
                        coordinates='existing comparison shared Z-up points')
        target.parent.mkdir(parents=True, exist_ok=True)
        with np.load(path, allow_pickle=False) as previous:
            np.savez_compressed(target, points=previous['points'], labels=previous['gt_labels'],
                                metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)))
        records.append(dict(path=str(target), **metadata))
    return records


def build_cache(dataset=DEFAULT_DATASET, output=DEFAULT_OUTPUT, *, seed=20261026,
                train_count=512, validation_count=128, workers=8,
                existing=Path('/data/jizy/phys_world_outputs/particulate')):
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    pools = defaultdict(list)
    for row in rows:
        if (row.get('status') not in ('usable', 'ready') or row.get('parts', 0) <= 1
                or row['source_dataset'] not in SOURCES):
            continue
        split = 'validation' if asset_validation_split(row['asset_id']) else 'train'
        pools[split, row['source_dataset'], bool(row.get('motion_components', 0))].append(row)
    rng = np.random.default_rng(seed)
    for key in sorted(pools):
        pools[key].sort(key=lambda row: row['asset_id'])
        rng.shuffle(pools[key])
    targets, plan, offsets = {}, [], {}
    for split, count in [('train', train_count), ('validation', validation_count)]:
        for (source, moving), target in _targets(count).items():
            key = split, source, moving
            if len(pools[key]) < target:
                raise ValueError(f'not enough candidates for {key}: {len(pools[key])} < {target}')
            targets[key], offsets[key] = target, 0
            plan.append(dict(split=split, source=source, moving=moving, target=target,
                             eligible=len(pools[key]),
                             preselected=[row['asset_id'] for row in pools[key][:target]],
                             reserve=[row['asset_id'] for row in pools[key][target:target * 4 + 16]]))
    protocol = dict(seed=seed, split_seed=93, validation_fraction=.1, dataset_root=str(dataset),
                    dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    train_count=train_count, validation_count=validation_count, points=8192,
                    source_balance='as equal as possible across five sources',
                    moving_ratio=.8, geometry='original unified mesh, no source-specific rotation',
                    sampling='fixed area-uniform surface points; independent source part labels',
                    preselection=plan)
    _write_json(output / 'selection_plan.json', protocol)
    diagnostics = _diagnostics(output, Path(existing))
    accepted, rejected = defaultdict(list), []
    started = time.monotonic()
    # Spawn ensures no caller's CUDA state is inherited even when called after
    # model loading. Workers only import NumPy/trimesh mesh code.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while True:
            jobs, job_groups = [], []
            for key, target in targets.items():
                deficit = target - len(accepted[key])
                if deficit <= 0:
                    continue
                start = offsets[key]
                group = pools[key][start:start + deficit]
                offsets[key] += len(group)
                if not group:
                    # The requested 80/20 is relaxed only after exhausting that
                    # entire status/source/split group, and explicitly recorded.
                    raise RuntimeError(f'exhausted reserve for {key}; missing {deficit}')
                for row in group:
                    jobs.append((str(dataset), str(output), row, key[0], seed))
                    job_groups.append(key)
            if not jobs:
                break
            for key, result in zip(job_groups, pool.map(_build_one, jobs, chunksize=1)):
                if result['status'] == 'success':
                    accepted[key].append(result)
                else:
                    rejected.append(result)
                done = sum(len(group) for group in accepted.values())
                print(f'CACHE {done}/{train_count + validation_count} '
                      f'{result["status"]} {result["asset_id"]} rejects={len(rejected)}', flush=True)
                if done % 20 == 0 or result['status'] != 'success':
                    _write_json(output / 'progress.json', dict(accepted=done, rejected=rejected,
                                                             seconds=time.monotonic() - started))
    train = [row for key, group in accepted.items() if key[0] == 'train' for row in group]
    validation = [row for key, group in accepted.items() if key[0] == 'validation' for row in group]
    # Interleave sources and moving/static for stable, representative prefixes.
    def interleave(records, local_seed):
        local_rng = np.random.default_rng(local_seed)
        source_groups = {source: [row for row in records if row['source'] == source] for source in SOURCES}
        for group in source_groups.values():
            local_rng.shuffle(group)
        interleaved = []
        for index in range(max(map(len, source_groups.values()))):
            for source in SOURCES:
                if index < len(source_groups[source]):
                    interleaved.append(source_groups[source][index])
        return interleaved
    train = interleave(train, seed + 10)
    validation = interleave(validation, seed + 11)
    # Alternating allocation would correlate source with set when five sources
    # are interleaved, but gives at most one count imbalance per source here.
    tune = validation[::2]
    confirm = validation[1::2]
    assert len(set(row['asset_id'] for row in train + validation)) == train_count + validation_count
    assert not any(asset_validation_split(row['asset_id']) for row in train)
    assert all(asset_validation_split(row['asset_id']) for row in validation)
    groups = dict(train=train, validation=validation, tune=tune, confirm=confirm, diagnostic32=diagnostics)
    manifest = dict(protocol=protocol, **{name: [row['path'] for row in group] for name, group in groups.items()},
                    rows={name: group for name, group in groups.items()}, rejected=rejected,
                    counts={name: dict(objects=len(group), by_source=dict(Counter(row['source'] for row in group)),
                                      moving=sum(bool(row.get('moving', False)) for row in group))
                            for name, group in groups.items()},
                    seconds=time.monotonic() - started)
    _write_json(output / 'manifest.json', manifest)
    print(json.dumps(manifest['counts'], indent=2), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--train-count', type=int, default=512)
    parser.add_argument('--validation-count', type=int, default=128)
    parser.add_argument('--workers', type=int, default=8)
    arguments = parser.parse_args()
    build_cache(arguments.dataset, arguments.output, seed=arguments.seed,
                train_count=arguments.train_count, validation_count=arguments.validation_count,
                workers=arguments.workers)
