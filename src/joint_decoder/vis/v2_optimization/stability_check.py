#!/usr/bin/env python3
"""Paired CPU KMeans stability comparison of two saved evaluation directories.

No network inference and no GT-assisted feature fitting are performed. GT is
used for the oracle number of clusters and Hungarian/ARI metrics, as in the
existing evaluation protocol. The 4096 fit points stay fixed across cluster
seeds. Bootstrap intervals resample objects after averaging each object's
paired results across cluster seeds, rather than treating seeds as objects.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


DEFAULT_SEEDS = (0, 1, 2, 3, 4, 93)
METRICS = ("ari", "matched_part_miou")


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def _collect(directory):
    directory = Path(directory)
    prediction_dir = directory / "predictions"
    if not prediction_dir.is_dir():
        prediction_dir = directory
    paths = sorted(prediction_dir.glob("*.npz"))
    if not paths:
        raise ValueError(f"no prediction NPZs in {prediction_dir}")
    records = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if "embeddings" not in data:
                raise ValueError(f"missing embeddings: {path}")
            metadata = json.loads(str(data["metadata"].item())) if "metadata" in data else {}
        asset = str(metadata.get("asset_id", path.stem))
        if asset in records:
            raise ValueError(f"duplicate asset {asset!r} in {prediction_dir}")
        records[asset] = (path, metadata)
    return records


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        labels_key = "labels" if "labels" in data else "gt_labels"
        result = {"points": np.asarray(data["points"]),
                  "labels": np.asarray(data[labels_key]),
                  "embeddings": np.asarray(data["embeddings"])}
        if "fit_ids" in data:
            result["saved_fit_ids"] = np.asarray(data["fit_ids"])
        if "source_part_ids" in data:
            result["source_part_ids"] = np.asarray(data["source_part_ids"])
    z, y, points = result["embeddings"], result["labels"], result["points"]
    if z.ndim != 2 or y.ndim != 1 or points.shape != (len(y), 3) or len(z) != len(y) or not len(y):
        raise ValueError(f"invalid embeddings/GT/points shapes in {path}")
    if not np.isfinite(z).all() or not np.isfinite(points).all():
        raise ValueError(f"nonfinite embeddings or points in {path}")
    if not np.issubdtype(y.dtype, np.integer) or (y < 0).any():
        raise ValueError(f"nonnegative integer GT labels required in {path}")
    result["stored_embedding_dtype"] = str(z.dtype)
    z = z.astype(np.float32)
    lengths = np.linalg.norm(z, axis=1, keepdims=True)
    result["zero_embedding_points"] = int((lengths[:, 0] < 1e-8).sum())
    result["embeddings"] = z / np.maximum(lengths, 1e-8)
    return result


def _matched_inputs(base, candidate, fit_seed):
    if not np.array_equal(base["points"], candidate["points"]):
        raise ValueError("baseline/candidate points differ")
    if not np.array_equal(base["labels"], candidate["labels"]):
        raise ValueError("baseline/candidate GT labels differ")
    if "source_part_ids" in base and "source_part_ids" in candidate:
        if not np.array_equal(base["source_part_ids"], candidate["source_part_ids"]):
            raise ValueError("baseline/candidate source part IDs differ")
    n = len(base["labels"])
    fit_ids = np.random.default_rng(fit_seed).choice(n, min(n, 4096), replace=False)
    checks = {}
    for name, data in (("baseline", base), ("candidate", candidate)):
        if "saved_fit_ids" in data:
            checks[name] = bool(np.array_equal(data["saved_fit_ids"], fit_ids))
        else:
            checks[name] = None
    # Reconstruct the fit set from the fixed seed even for caches whose old
    # saved fit set differs; record that difference explicitly in the report.
    return fit_ids, checks


def _cluster(z, truth, fit_ids, seed, n_init):
    original_ids, gt = np.unique(truth, return_inverse=True)
    k = len(original_ids)
    if len(fit_ids) < k:
        raise ValueError("fewer KMeans fit points than GT parts")
    fit = KMeans(n_clusters=k, n_init=n_init, random_state=seed,
                 max_iter=300, algorithm="lloyd").fit(z[fit_ids])
    raw = fit.predict(z)
    overlap = np.bincount(gt * k + raw, minlength=k * k).reshape(k, k)
    rows, columns = linear_sum_assignment(-overlap)
    # Same overlap-maximizing Hungarian alignment as evaluate.py, followed by
    # one IoU per GT part and a macro average over those parts.
    intersection = overlap[rows, columns]
    gt_count = np.bincount(gt, minlength=k)[rows]
    prediction_count = np.bincount(raw, minlength=k)[columns]
    iou = intersection / np.maximum(gt_count + prediction_count - intersection, 1)
    return {"seed": int(seed), "n_init": int(n_init),
            "ari": float(adjusted_rand_score(gt, raw)),
            "matched_part_miou": float(iou.mean()),
            "inertia": float(fit.inertia_), "iterations": int(fit.n_iter_),
            "actual_clusters": int(len(np.unique(raw)))}


def _statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "variance": float(values.var(ddof=0)),
            "std": float(values.std(ddof=0)), "min": float(values.min()),
            "max": float(values.max())}


def _side_summary(records):
    return {metric: _statistics([row[metric] for row in records]) for metric in METRICS}


def _bootstrap(delta, iterations, seed):
    """Resample independent objects, keeping paired cluster seeds together."""
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    # Bound temporary allocations for larger heldout sets.
    for start in range(0, iterations, 1000):
        count = min(1000, iterations - start)
        ids = rng.integers(len(delta), size=(count, len(delta)))
        means[start:start + count] = delta[ids].mean(axis=1)
    return {"mean_delta": float(delta.mean()), "median_object_delta": float(np.median(delta)),
            "bootstrap95_object_paired": np.quantile(means, [.025, .975]).tolist(),
            "bootstrap_std": float(means.std(ddof=0)),
            "objects_improved_gt_1e-4": int((delta > 1e-4).sum()),
            "objects_regressed_lt_minus1e-4": int((delta < -1e-4).sum()),
            "objects_tied_within_1e-4": int((np.abs(delta) <= 1e-4).sum())}


def compare(baseline, candidate, *, seeds=DEFAULT_SEEDS, fit_seed=93,
            bootstrap_iterations=20000, bootstrap_seed=329,
            n_init50_top=0, threads=1, verbose=True):
    """Return a JSON-serializable paired stability report (CPU only)."""
    seeds = tuple(int(s) for s in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("cluster seeds must be a nonempty unique sequence")
    if bootstrap_iterations < 1 or threads < 1 or n_init50_top < 0:
        raise ValueError("invalid bootstrap/thread/sensitivity budget")
    base_paths, candidate_paths = _collect(baseline), _collect(candidate)
    if base_paths.keys() != candidate_paths.keys():
        raise ValueError("asset sets differ: " + json.dumps({
            "only_baseline": sorted(base_paths.keys() - candidate_paths.keys()),
            "only_candidate": sorted(candidate_paths.keys() - base_paths.keys())}))
    started = time.monotonic()
    objects = []
    with threadpool_limits(limits=threads):
        for index, asset in enumerate(sorted(base_paths)):
            base_path, metadata = base_paths[asset]
            candidate_path, _ = candidate_paths[asset]
            base, cand = _load(base_path), _load(candidate_path)
            try:
                fit_ids, fit_checks = _matched_inputs(base, cand, fit_seed)
            except ValueError as error:
                raise ValueError(f"{asset}: {error}") from error
            row = {"asset_id": asset, "key": metadata.get("key", base_path.stem),
                   "source": metadata.get("source", metadata.get("source_dataset")),
                   "point_count": len(base["labels"]),
                   "parts": int(len(np.unique(base["labels"]))),
                   "fit_points": len(fit_ids),
                   "fit_gt_part_count": int(len(np.unique(base["labels"][fit_ids]))),
                   "saved_fit_ids_match_fixed_seed": fit_checks,
                   "points_sha256": hashlib.sha256(base["points"].tobytes()).hexdigest(),
                   "labels_sha256": hashlib.sha256(base["labels"].tobytes()).hexdigest(),
                   "baseline_path": str(base_path), "candidate_path": str(candidate_path)}
            for side, data in (("baseline", base), ("candidate", cand)):
                results = [_cluster(data["embeddings"], data["labels"], fit_ids, seed, 5)
                           for seed in seeds]
                row[side] = {"stored_embedding_dtype": data["stored_embedding_dtype"],
                             "embedding_dim": data["embeddings"].shape[1],
                             "zero_embedding_points": data["zero_embedding_points"],
                             "per_seed": results, "summary": _side_summary(results)}
            row["paired"] = {metric: _statistics([
                c[metric] - b[metric] for b, c in zip(row["baseline"]["per_seed"],
                                                   row["candidate"]["per_seed"])])
                for metric in METRICS}
            objects.append(row)
            if verbose and (index == 0 or (index + 1) % 8 == 0 or index + 1 == len(base_paths)):
                print(f"STABILITY {index + 1}/{len(base_paths)} {asset} "
                      f"ARI {row['baseline']['summary']['ari']['mean']:.4f} -> "
                      f"{row['candidate']['summary']['ari']['mean']:.4f}", flush=True)

        # Optional stronger-restart diagnostic only for the most seed-sensitive
        # objects. This checks the minimum-SSE solution rather than selecting
        # a high-ARI partition, and never changes the default seed aggregate.
        sensitive = sorted(objects, key=lambda row: max(
            row[side]["summary"][metric]["max"] - row[side]["summary"][metric]["min"]
            for side in ("baseline", "candidate") for metric in METRICS), reverse=True)
        for row in sensitive[:n_init50_top]:
            base, cand = _load(row["baseline_path"]), _load(row["candidate_path"])
            fit_ids, _ = _matched_inputs(base, cand, fit_seed)
            row["n_init50_diagnostic"] = {
                side: _cluster(data["embeddings"], data["labels"], fit_ids, 93, 50)
                for side, data in (("baseline", base), ("candidate", cand))}

    summary = {"objects": len(objects), "baseline": {}, "candidate": {}, "paired": {}}
    for metric in METRICS:
        for side in ("baseline", "candidate"):
            matrix = np.array([[item[metric] for item in row[side]["per_seed"]]
                               for row in objects])
            summary[side][metric] = {
                "object_macro_mean_over_seeds": float(matrix.mean()),
                "mean_within_object_seed_variance": float(matrix.var(axis=1, ddof=0).mean()),
                "mean_within_object_seed_std": float(matrix.std(axis=1, ddof=0).mean()),
                "object_macro_per_seed": {str(seed): float(matrix[:, i].mean())
                                          for i, seed in enumerate(seeds)},
                "object_macro_seed_std": float(matrix.mean(axis=0).std(ddof=0))}
        delta = np.array([row["paired"][metric]["mean"] for row in objects])
        summary["paired"][metric] = _bootstrap(delta, bootstrap_iterations, bootstrap_seed)
        summary["paired"][metric]["object_macro_delta_per_seed"] = {
            str(seed): float(np.mean([row["candidate"]["per_seed"][i][metric]
                                      - row["baseline"]["per_seed"][i][metric]
                                      for row in objects])) for i, seed in enumerate(seeds)}
    dtypes = {side: dict(Counter(row[side]["stored_embedding_dtype"] for row in objects))
              for side in ("baseline", "candidate")}
    report = {
        "protocol": {"created_utc": datetime.now(timezone.utc).isoformat(),
                     "baseline": str(Path(baseline).resolve()),
                     "candidate": str(Path(candidate).resolve()),
                     "network_inference": False, "device": "CPU",
                     "cluster_seeds": list(seeds), "kmeans_n_init": 5,
                     "kmeans_algorithm": "lloyd", "kmeans_max_iter": 300,
                     "fit_seed": fit_seed, "fit_points": "min(N,4096), common to both models and all seeds",
                     "oracle_gt_part_count": True,
                     "gt_use": "cluster count, exact input matching, ARI, overlap-max Hungarian/mIoU only",
                     "embedding_preprocessing": "stored dtype recorded, convert FP32, L2 normalize",
                     "stored_embedding_dtypes": dtypes,
                     "all_embeddings_stored_float32": all(set(v) == {"float32"} for v in dtypes.values()),
                     "bootstrap_iterations": bootstrap_iterations, "bootstrap_seed": bootstrap_seed,
                     "bootstrap_unit": "object; first average paired deltas across cluster seeds",
                     "seed_variance_ddof": 0, "cpu_threads": threads,
                     "n_init50_top": n_init50_top, "n_init50_seed": 93,
                     "sensitivity_selection": "largest ARI/mIoU range over seeds in either model",
                     "n_init50_affects_main_aggregate": False,
                     "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                                  "scipy": scipy.__version__, "sklearn": sklearn.__version__}},
        "summary": summary, "objects": objects,
        "seconds": time.monotonic() - started,
        "caveats": ["Intervals describe these paired heldout objects and do not correct checkpoint selection on the same tune set.",
                    "KMeans seed variance is algorithmic variability, not training-seed uncertainty.",
                    "FP16 source caches can shift near-tied partitions; use fresh FP32 embeddings for final comparisons.",
                    "The part count is supplied from GT; this does not evaluate automatic part-count prediction."]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--fit-seed", type=int, default=93)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bootstrap-iterations", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=329)
    parser.add_argument("--n-init50-top", type=int, default=0,
                        help="run n_init50/seed93 only on this many most seed-sensitive objects")
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate, seeds=args.seeds,
                     fit_seed=args.fit_seed, threads=args.threads,
                     bootstrap_iterations=args.bootstrap_iterations,
                     bootstrap_seed=args.bootstrap_seed, n_init50_top=args.n_init50_top)
    _write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
