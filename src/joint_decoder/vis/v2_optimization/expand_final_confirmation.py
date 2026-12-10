#!/usr/bin/env python3
"""Expand untouched confirmation selection using dataset metadata only.

This script has no prediction/report reader. Its only evaluation-related input
is the original *selection/cache* manifest, never model evaluation results.
"""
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


def _final_one(job):
    dataset, output, row, seed = job
    output = Path(output)
    key = row['source_dataset'] + '_' + hashlib.sha256(row['asset_id'].encode()).hexdigest()[:14]
    destination = output / 'final_confirmation' / (key + '.npz')
    if destination.exists():
        try:
            with np.load(destination, allow_pickle=False) as cache:
                metadata = json.loads(str(cache['metadata'].item()))
                if (metadata['asset_id'] != row['asset_id'] or metadata['split'] != 'validation'
                        or metadata['sample_seed'] != _object_seed(seed, row['asset_id'])
                        or len(np.unique(cache['labels'])) < 2 or 'norm_vertices' not in cache):
                    raise ValueError('previous final confirmation cache protocol mismatch')
            return dict(status='success', path=str(destination), resumed=True, **metadata)
        except Exception as error:
            return dict(status='rejected', asset_id=row['asset_id'], source=row['source_dataset'], error=str(error))
    result = _build_one((dataset, str(output / 'final_confirmation' / '_staging'), row, 'validation', seed))
    if result['status'] == 'success':
        destination.parent.mkdir(parents=True, exist_ok=True)
        Path(result['path']).replace(destination)
        result['path'] = str(destination)
    return result


def expand(dataset=DEFAULT_DATASET, output=DEFAULT_OUTPUT, *, seed=20261026, workers=8):
    output, dataset = Path(output), Path(dataset)
    original_path = output / 'manifest.json'
    original_bytes = original_path.read_bytes()
    original = json.loads(original_bytes)
    kept = list(original['rows']['confirm'])
    if len(kept) != 64:
        raise ValueError('expected exactly64 original confirmation selection rows')
    # Use only selected asset metadata, without opening any old predictions or
    # reading model scores. All128 original validation assets are excluded from
    # the192 additional draws; the64 original confirm assets are retained.
    excluded = {row['asset_id'] for group in ('train', 'validation', 'tune', 'confirm', 'diagnostic32')
                for row in original['rows'][group]}
    existing_counts = Counter(row['source'] for row in kept)
    existing_moving = Counter(row['source'] for row in kept if row['moving'])
    final_quotas = _source_quotas(256)
    targets, cumulative, previous = {}, 0, 0
    for source, quota in final_quotas.items():
        cumulative += quota
        final_moving = round(cumulative * .8) - previous
        previous += final_moving
        moving_extra = final_moving - existing_moving[source]
        total_extra = quota - existing_counts[source]
        if not 0 <= moving_extra <= total_extra:
            raise ValueError(f'cannot satisfy balanced moving quota for {source}')
        targets[source, True] = moving_extra
        targets[source, False] = total_extra - moving_extra
    pools = defaultdict(list)
    dataset_manifest = dataset / 'manifest.jsonl'
    for line in dataset_manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row.get('status') not in ('ready', 'usable') or row.get('parts', 0) < 2
                or row['asset_id'] in excluded or row['source_dataset'] not in SOURCES
                or not asset_validation_split(row['asset_id'])):
            continue
        pools[row['source_dataset'], bool(row.get('motion_components', 0))].append(row)
    rng = np.random.default_rng(seed)
    offsets, plan = {}, []
    for key in sorted(pools):
        pools[key].sort(key=lambda row: row['asset_id'])
        rng.shuffle(pools[key])
    for key, target in targets.items():
        offsets[key] = 0
        if len(pools[key]) < target:
            raise ValueError(f'insufficient eligible assets: {key}')
        plan.append(dict(source=key[0], moving=key[1], additional_target=target,
                         eligible=len(pools[key]),
                         preselected=[row['asset_id'] for row in pools[key][:target]],
                         reserve=[row['asset_id'] for row in pools[key][target:target * 4 + 16]]))
    declaration = dict(
        selection_frozen_utc=datetime.now(timezone.utc).isoformat(),
        selection_order='expanded before any confirmation metric or prediction was inspected',
        evidence_scope='script reads original cache-selection manifest and dataset manifest/meshes only; no model evaluation report or prediction path is read',
        user_context='root requested expansion while confirmation evaluations had not yet been generated',
        seed=seed, split_seed=93, validation_fraction=.1, original_confirm_count=64,
        additional_count=192, final_confirm_count=256,
        final_source_quotas=final_quotas, final_moving_target=205,
        original_selection_manifest=str(original_path),
        original_selection_manifest_sha256=hashlib.sha256(original_bytes).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256(dataset_manifest.read_bytes()).hexdigest(),
        excluded_existing_asset_count=len(excluded), excluded_asset_ids=sorted(excluded),
        original_confirm_asset_ids=[row['asset_id'] for row in kept],
        eligibility='actual hash-validation split, usable/ready, annotation parts>1; at least2 sampled independent parts after geometry load',
        cache_protocol='8192fixed area-uniform points, independent compact GT parts, source-frame unit sphere and norm_vertices; same as data_cache.py',
        preselection=plan)
    selection_path = output / 'final_confirmation_selection.json'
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
                    raise RuntimeError(f'exhausted eligible reserve for {key}')
                for row in reserve:
                    jobs.append((str(dataset), str(output), row, seed))
                    groups.append(key)
            if not jobs:
                break
            for key, result in zip(groups, pool.map(_final_one, jobs, chunksize=1)):
                if result['status'] == 'success':
                    accepted[key].append(result)
                else:
                    rejected.append(result)
                count = sum(len(group) for group in accepted.values())
                print(f'FINAL_CACHE {count}/192 {result["status"]} {result["asset_id"]} rejects={len(rejected)}', flush=True)
    extra_groups = {source: [row for key, group in accepted.items() if key[0] == source for row in group]
                    for source in SOURCES}
    rng = np.random.default_rng(seed + 256)
    for group in extra_groups.values():
        rng.shuffle(group)
    extra = [extra_groups[source][index] for index in range(max(map(len, extra_groups.values())))
             for source in SOURCES if index < len(extra_groups[source])]
    if len(extra) != 192:
        raise ValueError('additional confirmation count mismatch')
    assert not any(row['asset_id'] in excluded for row in extra)
    confirm = kept + extra
    assert len({row['asset_id'] for row in confirm}) == 256
    assert all(asset_validation_split(row['asset_id']) for row in confirm)
    final = deepcopy(original)
    final['confirm'] = [row['path'] for row in confirm]
    final['rows']['confirm'] = confirm
    final['counts']['confirm'] = dict(objects=len(confirm),
        by_source=dict(Counter(row['source'] for row in confirm)), moving=sum(row['moving'] for row in confirm))
    final['protocol']['final_confirmation'] = dict(selection_declaration=str(selection_path),
        original_confirm_count=64, additional_count=192, final_confirm_count=256,
        not_used_for_candidate_selection=True)
    final['final_confirmation_rejected'] = rejected
    final['final_confirmation_build_seconds'] = time.monotonic() - started
    destination = output / 'final_confirm_manifest.json'
    _write_json(destination, final)
    declaration.update(status='complete', final_counts=final['counts']['confirm'],
                       additional_asset_ids=[row['asset_id'] for row in extra],
                       rejected=rejected, seconds=time.monotonic() - started,
                       final_manifest=str(destination))
    _write_json(selection_path, declaration)
    assert original_path.read_bytes() == original_bytes, 'original manifest changed during expansion'
    print(json.dumps(dict(manifest=str(destination), counts=final['counts']['confirm'],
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
