"""Fixed point/seed evaluation shared by the v2 optimization experiments.

The deployable diagnostic uses oracle part count, but never GT prototypes.
The separate prototype probe intentionally uses GT labels on disjoint support
points; it diagnoses representation quality rather than a deployable pipeline.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import time
import traceback

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import torch


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def _unit(z):
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError('embeddings must be finite [N,D]')
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def _part_metrics(gt, predicted, k):
    rows = []
    n = len(gt)
    for part in range(k):
        a, b = gt == part, predicted == part
        count, predicted_count = int(a.sum()), int(b.sum())
        intersection, union = int((a & b).sum()), int((a | b).sum())
        rows.append(dict(part=part, count=count, fraction=count / n,
                         predicted_count=predicted_count, intersection=intersection,
                         iou=intersection / max(union, 1),
                         recall=intersection / max(count, 1),
                         precision=intersection / max(predicted_count, 1)))
    return rows


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def cluster_embeddings(embeddings, gt, fit_ids=None, *, seed=93, num_threads=8):
    """Return raw clusters, Hungarian aligned clusters, and full metrics."""
    z = _unit(embeddings)
    original_ids, gt = np.unique(np.asarray(gt, dtype=np.int64), return_inverse=True)
    n, k = len(gt), len(original_ids)
    if len(z) != n or not n:
        raise ValueError('one GT label per embedding is required')
    if fit_ids is None:
        fit_ids = np.random.default_rng(seed).choice(n, min(n, 4096), replace=False)
    fit_ids = np.asarray(fit_ids, dtype=np.int64)
    if len(fit_ids) < k:
        raise ValueError('number of KMeans fit points is smaller than GT part count')
    fit = KMeans(n_clusters=k, n_init=5, random_state=seed, max_iter=300)
    with threadpool_limits(limits=num_threads):
        raw = fit.fit(z[fit_ids]).predict(z).astype(np.int32)
    overlap = np.bincount(gt * k + raw, minlength=k * k).reshape(k, k)
    rows, columns = linear_sum_assignment(-overlap)
    mapping = np.zeros(k, dtype=np.int32)
    mapping[columns] = rows
    aligned = mapping[raw]
    per_part = _part_metrics(gt, aligned, k)
    # Best IoU lets a reader distinguish mismatched cluster allocation from
    # parts that are absent in the learned partition altogether.
    sizes = np.bincount(gt, minlength=k)
    predicted_sizes = np.bincount(raw, minlength=k)
    best = overlap / np.maximum(sizes[:, None] + predicted_sizes[None] - overlap, 1)
    for part, row in enumerate(per_part):
        row['best_cluster_iou'] = float(best[part].max())
        row['source_part_id'] = int(original_ids[part])
    small = [row for row in per_part if row['fraction'] <= .01]
    tiny = [row for row in per_part if row['count'] <= 64]
    metrics = dict(ari=float(adjusted_rand_score(gt, raw)),
                   nmi=float(normalized_mutual_info_score(gt, raw)),
                   matched_point_accuracy=float(np.mean(gt == aligned)),
                   matched_part_miou=_mean(row['iou'] for row in per_part),
                   per_part_iou=[row['iou'] for row in per_part], per_part=per_part,
                   small_part_miou=_mean(row['iou'] for row in small),
                   small_part_recall=_mean(row['recall'] for row in small),
                   small_part_count=len(small),
                   tiny_part_miou=_mean(row['iou'] for row in tiny),
                   tiny_part_count=len(tiny), k=k, actual_clusters=len(np.unique(raw)),
                   fit_gt_part_count=len(np.unique(gt[fit_ids])),
                   kmeans_iterations=int(fit.n_iter_))
    return raw, aligned, metrics


def prototype_probe(embeddings, gt, *, seed=329, max_support_per_part=128):
    """Disjoint GT support/query probe. Never used for cluster predictions."""
    z = _unit(embeddings)
    gt = np.asarray(gt, dtype=np.int64)
    rng = np.random.default_rng(seed)
    prototypes, classes, support, query = [], [], [], []
    for part in np.unique(gt):
        ids = rng.permutation(np.flatnonzero(gt == part))
        if len(ids) < 4:
            continue
        count = min(max_support_per_part, max(2, len(ids) // 2))
        classes.append(int(part))
        support.extend(ids[:count])
        query.extend(ids[count:])
        prototypes.append(z[ids[:count]].mean(0))
    query = np.asarray(query, dtype=np.int64)
    support = np.asarray(support, dtype=np.int64)
    if not len(query):
        return dict(ari=None, accuracy=None, part_miou=None, classes=0,
                    support_points=0, query_points=0), query, np.empty(0, np.int32)
    predicted = np.asarray(classes, dtype=np.int32)[np.argmax(z[query] @ _unit(prototypes).T, 1)]
    truth = gt[query]
    per_part = []
    for part in classes:
        a, b = truth == part, predicted == part
        per_part.append(float((a & b).sum() / max((a | b).sum(), 1)))
    metrics = dict(ari=float(adjusted_rand_score(truth, predicted)),
                   accuracy=float(np.mean(truth == predicted)), part_miou=_mean(per_part),
                   classes=len(classes), support_points=len(support), query_points=len(query))
    return metrics, query, predicted


def summarize(records):
    """Object macro metrics plus pooled GT-part macro/small-part metrics."""
    valid = [row for row in records if row.get('status') == 'success']
    summary = dict(objects=len(valid), failed_objects=len(records) - len(valid))
    scalar_metrics = ('ari', 'nmi', 'matched_point_accuracy', 'matched_part_miou')
    for name in scalar_metrics:
        summary[name] = _mean(row['metrics'][name] for row in valid)
    parts = [part for row in valid for part in row['metrics']['per_part']]
    small = [part for part in parts if part['fraction'] <= .01]
    tiny = [part for part in parts if part['count'] <= 64]
    summary.update(part_count=len(parts),
                   part_macro_miou=_mean(part['iou'] for part in parts),
                   part_macro_recall=_mean(part['recall'] for part in parts),
                   small_part_count=len(small), small_part_miou=_mean(part['iou'] for part in small),
                   small_part_recall=_mean(part['recall'] for part in small),
                   tiny_part_count=len(tiny), tiny_part_miou=_mean(part['iou'] for part in tiny))
    for name in ('ari', 'accuracy', 'part_miou'):
        summary['prototype_probe_' + name] = _mean(
            row['prototype_probe'][name] for row in valid if row['prototype_probe'][name] is not None)
    return summary


def evaluate(model, paths, device, output, *, max_objects=None, precision='bf16',
             save_embeddings=False, seed=93, fps_seed=42, num_threads=8,
             tag=None, preserve_rng=True, strict=True, verbose=True):
    """Evaluate ready models on NPZ caches, returning the persisted report.

    ``paths`` is a sequence (order preserved), one NPZ path, or a directory.
    Caches contain points[N,3], labels[N], and an optional scalar JSON metadata.
    Explicit metadata.fps_seed preserves the old diagnostic-32 FPS exactly.
    Predictions always save points/GT/raw+aligned clusters; optional embeddings
    are unit-normalized float32 for subsequent CPU clustering stability checks.
    The model's train/eval state and CPU/selected-device torch RNG are restored.
    """
    if isinstance(paths, (str, Path)):
        source = Path(paths)
        paths = sorted(source.glob('*.npz')) if source.is_dir() else [source]
    paths = [Path(path) for path in paths]
    if max_objects is not None:
        paths = paths[:max_objects]
    if not paths:
        raise ValueError('evaluation paths are empty')
    device = torch.device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction_dir = output / 'predictions'
    prediction_dir.mkdir(exist_ok=True)
    cuda_devices = []
    if device.type == 'cuda':
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    rng_context = torch.random.fork_rng(devices=cuda_devices) if preserve_rng else nullcontext()
    was_training = model.training
    records = []
    protocol = dict(tag=tag, cache_paths=[str(path) for path in paths], objects=len(paths),
                    network_input='points only; no GT', precision=precision,
                    fps_seed='metadata.fps_seed else fps_seed + stable asset SHA256',
                    fallback_fps_seed=fps_seed, fit_points=4096, kmeans_seed=seed,
                    kmeans_n_init=5, kmeans_max_iter=300, oracle_k=True,
                    gt_use='part count, Hungarian metrics/color matching, separate GT prototype probe',
                    small_part_definition='<=1 percent of sampled points',
                    tiny_part_definition='<=64 sampled points',
                    prototype_probe='GT support max128/part, disjoint heldout query; diagnostic only',
                    prototype_seed=329, save_embeddings=save_embeddings)
    _write_json(output / 'protocol.json', protocol)
    started = time.monotonic()
    try:
        model.eval()
        with rng_context, torch.no_grad():
            for index, path in enumerate(paths):
                tick = time.monotonic()
                record = dict(path=str(path), index=index)
                try:
                    with np.load(path, allow_pickle=False) as data:
                        points = np.asarray(data['points'], dtype=np.float32)
                        labels_key = 'labels' if 'labels' in data else 'gt_labels'
                        ids, gt = np.unique(np.asarray(data[labels_key], dtype=np.int64), return_inverse=True)
                        metadata = json.loads(str(data['metadata'].item())) if 'metadata' in data else {}
                    if points.shape != (len(gt), 3) or not np.isfinite(points).all():
                        raise ValueError('finite points[N,3] matching labels required')
                    asset = str(metadata.get('asset_id', path.stem))
                    stable = int.from_bytes(hashlib.sha256(asset.encode()).digest()[:4], 'big')
                    object_seed = int(metadata.get('fps_seed', (fps_seed + stable) % (2 ** 31)))
                    torch.random.default_generator.manual_seed(object_seed)
                    if cuda_devices:
                        torch.cuda.default_generators[cuda_devices[0]].manual_seed(object_seed)
                    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(precision)
                    amp = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                    with amp:
                        result = model({'points': torch.as_tensor(points, device=device)})
                    z = result['part_embeddings'].detach().float().cpu().numpy()
                    del result
                    if z.ndim == 3 and z.shape[0] == 1:
                        z = z[0]
                    z = _unit(z)
                    fit_ids = np.random.default_rng(seed).choice(len(gt), min(len(gt), 4096), replace=False)
                    raw, aligned, metrics = cluster_embeddings(z, gt, fit_ids, seed=seed, num_threads=num_threads)
                    probe, probe_ids, probe_labels = prototype_probe(z, gt)
                    key = re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(metadata.get('key', path.stem)))
                    prediction_path = prediction_dir / (key + '.npz')
                    arrays = dict(points=points, labels=gt.astype(np.int32), source_part_ids=ids,
                                  clusters=raw, aligned=aligned, fit_ids=fit_ids.astype(np.int32),
                                  probe_query_ids=probe_ids.astype(np.int32), probe_labels=probe_labels,
                                  metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)))
                    if save_embeddings:
                        arrays['embeddings'] = z.astype(np.float32)
                    np.savez_compressed(prediction_path, **arrays)
                    record.update(metadata, status='success', metrics=metrics, prototype_probe=probe,
                                  fps_seed=object_seed, point_count=len(gt), embedding_dim=z.shape[1],
                                  prediction=str(prediction_path), seconds=time.monotonic() - tick)
                    if verbose:
                        print(f'EVAL {index + 1}/{len(paths)} {asset} ARI={metrics["ari"]:.4f} '
                              f'mIoU={metrics["matched_part_miou"]:.4f} probeARI={probe["ari"]} '
                              f'{record["seconds"]:.2f}s', flush=True)
                except Exception as error:
                    record.update(status='error', error=str(error), traceback=traceback.format_exc())
                    records.append(record)
                    _write_json(output / 'objects.json', records)
                    if strict:
                        raise
                    continue
                records.append(record)
                _write_json(output / 'objects.json', records)
    finally:
        model.train(was_training)
    by_source = {}
    for source in sorted({str(row.get('source', row.get('source_dataset', 'unknown'))) for row in records}):
        by_source[source] = summarize([row for row in records
            if str(row.get('source', row.get('source_dataset', 'unknown'))) == source])
    report = dict(protocol=protocol, summary=summarize(records), by_source=by_source,
                  objects=records, seconds=time.monotonic() - started)
    _write_json(output / 'summary.json', report)
    (output / 'metrics.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
    return report
