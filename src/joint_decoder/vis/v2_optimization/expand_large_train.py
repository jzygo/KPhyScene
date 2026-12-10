#!/usr/bin/env python3
"""Expand the fixed training cache without examining confirmation outputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from data_cache import (DEFAULT_DATASET, DEFAULT_OUTPUT, SOURCES, _build_one,
                        _object_seed, _source_quotas, _write_json,
                        asset_validation_split)


def _extra_one(job):
    dataset, output, row, seed = job
    output = Path(output)
    key = row['source_dataset'] + '_' + hashlib.sha256(row['asset_id'].encode()).hexdigest()[:14]
    destination = output / 'extra_train' / (key + '.npz')
    if destination.exists():
        try:
            with np.load(destination, allow_pickle=False) as cache:
                metadata = json.loads(str(cache['metadata'].item()))
                if (metadata['asset_id'] != row['asset_id'] or metadata['split'] != 'train'
                        or metadata['sample_seed'] != _object_seed(seed, row['asset_id'])
                        or len(np.unique(cache['labels'])) < 2 or 'norm_vertices' not in cache):
                    raise ValueError('previous extra training cache protocol mismatch')
            return dict(status='success', path=str(destination), resumed=True, **metadata)
        except Exception as error:
            return dict(status='rejected', asset_id=row['asset_id'], source=row['source_dataset'], error=str(error))
    result = _build_one((dataset, str(output / 'extra_train' / '_staging'), row, 'train', seed))
    if result['status'] == 'success':
        destination.parent.mkdir(parents=True, exist_ok=True)
        Path(result['path']).replace(destination)
        result['path'] = str(destination)
    return result


def expand(dataset=DEFAULT_DATASET, output=DEFAULT_OUTPUT, *, seed=20261026, workers=8):
    output, dataset = Path(output), Path(dataset)
    source_path = output / 'final_confirm_manifest.json'
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    original_path = output / 'manifest.json'
    original_bytes = original_path.read_bytes()
    kept = list(source['rows']['train'])
    if len(kept) != 512 or len(source['confirm']) != 256:
        raise ValueError('expected512 original training and256 final confirmation objects')
    excluded = {row['asset_id'] for group in ('train', 'validation', 'tune', 'confirm', 'diagnostic32')
                for row in source['rows'][group]}
    existing_counts = Counter(row['source'] for row in kept)
    existing_moving = Counter(row['source'] for row in kept if row['moving'])
    final_quotas = _source_quotas(2048)
    targets, cumulative, previous = {}, 0, 0
    for name, quota in final_quotas.items():
        cumulative += quota
        final_moving = round(cumulative * .8) - previous
        previous += final_moving
        moving_extra = final_moving - existing_moving[name]
        total_extra = quota - existing_counts[name]
        if not 0 <= moving_extra <= total_extra:
            raise ValueError(f'cannot satisfy balanced moving quota for{name}')
        targets[name, True] = moving_extra
        targets[name, False] = total_extra - moving_extra
    pools = defaultdict(list)
    dataset_manifest = dataset / 'manifest.jsonl'
    for line in dataset_manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row.get('status') not in ('ready', 'usable') or row.get('parts', 0) < 2
                or row['asset_id'] in excluded or row['source_dataset'] not in SOURCES
                or asset_validation_split(row['asset_id'])):
            continue
        pools[row['source_dataset'], bool(row.get('motion_components', 0))].append(row)
    rng = np.random.default_rng(seed)
    for key in sorted(pools):
        pools[key].sort(key=lambda row: row['asset_id'])
        rng.shuffle(pools[key])
    offsets, plan = {}, []
    for key, target in targets.items():
        offsets[key] = 0
        if len(pools[key]) < target:
            raise ValueError(f'insufficient eligible training assets:{key}')
        plan.append(dict(source=key[0], moving=key[1], additional_target=target,
                         eligible=len(pools[key]),
                         preselected=[row['asset_id'] for row in pools[key][:target]],
                         reserve=[row['asset_id'] for row in pools[key][target:target * 4 + 16]]))
    selection_path = output / 'large_train_selection.json'
    declaration = dict(
        selection_frozen_utc=datetime.now(timezone.utc).isoformat(), seed=seed,
        selection_basis='broaden training coverage before controlled optimizer/batch-size experiments; no confirmation result examined',
        evidence_scope='reads only cache-selection manifests, dataset manifest and training mesh geometry; no model evaluation or prediction files',
        original_train_count=512, additional_train_count=1536, final_train_count=2048,
        final_source_quotas=final_quotas, final_moving_target=1638,
        split_seed=93, validation_fraction=.1,
        source_selection_manifest=str(source_path),
        source_selection_manifest_sha256=hashlib.sha256(source_bytes).hexdigest(),
        original_manifest_sha256=hashlib.sha256(original_bytes).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256(dataset_manifest.read_bytes()).hexdigest(),
        excluded_existing_asset_count=len(excluded), excluded_asset_ids=sorted(excluded),
        eligibility='actual hash train split; usable/ready; annotation parts>1; at least2 sampled independent GT parts',
        cache_protocol='same8192 area-uniform points, independent compact parts, unit sphere and norm_vertices as data_cache.py',
        preselection=plan)
    _write_json(selection_path, declaration)
    accepted, rejected = defaultdict(list), []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while True:
            jobs, groups = [], []
            for key, target in targets.items():
                missing = target - len(accepted[key])
                if missing <= 0:
                    continue
                reserve = pools[key][offsets[key]:offsets[key] + missing]
                offsets[key] += len(reserve)
                if len(reserve) < missing:
                    raise RuntimeError(f'exhausted training reserve for{key}')
                for row in reserve:
                    jobs.append((str(dataset), str(output), row, seed))
                    groups.append(key)
            if not jobs:
                break
            for key, result in zip(groups, pool.map(_extra_one, jobs, chunksize=1)):
                if result['status'] == 'success':
                    accepted[key].append(result)
                else:
                    rejected.append(result)
                count = sum(len(group) for group in accepted.values())
                print(f'LARGE_TRAIN {count}/1536 {result["status"]} {result["asset_id"]} rejects={len(rejected)}', flush=True)
                if count % 100 == 0 or result['status'] != 'success':
                    _write_json(output / 'large_train_build_progress.json',
                                dict(accepted=count, rejected=rejected, seconds=time.monotonic() - started))
    source_groups = {name: [row for key, group in accepted.items() if key[0] == name for row in group]
                     for name in SOURCES}
    rng = np.random.default_rng(seed + 2048)
    for group in source_groups.values():
        rng.shuffle(group)
    extra = [source_groups[name][index] for index in range(max(map(len, source_groups.values())))
             for name in SOURCES if index < len(source_groups[name])]
    if len(extra) != 1536:
        raise ValueError('additional training count mismatch')
    assert not any(row['asset_id'] in excluded for row in extra)
    train = kept + extra
    assert len({row['asset_id'] for row in train}) == 2048
    assert not any(asset_validation_split(row['asset_id']) for row in train)
    final = deepcopy(source)
    final['train'] = [row['path'] for row in train]
    final['rows']['train'] = train
    final['counts']['train'] = dict(objects=len(train),
        by_source=dict(Counter(row['source'] for row in train)), moving=sum(row['moving'] for row in train))
    final['protocol']['large_training_pool'] = dict(selection_declaration=str(selection_path),
        original_count=512, additional_count=1536, final_count=2048)
    final['large_train_rejected'] = rejected
    final['large_train_build_seconds'] = time.monotonic() - started
    destination = output / 'large_train_manifest.json'
    _write_json(destination, final)
    declaration.update(status='complete', final_counts=final['counts']['train'],
                       additional_asset_ids=[row['asset_id'] for row in extra], rejected=rejected,
                       seconds=time.monotonic() - started, final_manifest=str(destination))
    _write_json(selection_path, declaration)
    assert source_path.read_bytes() == source_bytes, 'source selection manifest changed'
    assert original_path.read_bytes() == original_bytes, 'original selection manifest changed'
    print(json.dumps(dict(manifest=str(destination), counts=final['counts']['train'],
                         rejected=len(rejected), seconds=time.monotonic() - started), indent=2), flush=True)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    expand(args.dataset, args.output, seed=args.seed, workers=args.workers)
