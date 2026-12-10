"""Shared uniform scale and translation; never fit rotation or individual poses.

The production solver maximizes matched-object mean AABB IoU with four DOFs.
Positive uniform scale and translation transform AABBs exactly, so candidate
scoring uses only object bounds, without convex hulls or per-vertex operations.
The rotation-aware private helpers remain available for offline factor ablations.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from itertools import permutations, product
import time

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from pipeline.config import AlignmentConfig


METHOD = "shared_scale_translation_mean_object_aabb_iou_v1"
DESCRIPTION = "one shared GT-fitted uniform scale and 3D translation before scoring; rotation fixed to identity; no per-object transforms"


def _hull_vertices(vertices):
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) <= 8:
        return vertices
    try:
        return vertices[ConvexHull(vertices).vertices]
    except QhullError:
        # Coplanar meshes are valid inputs. No jitter or sampled approximation.
        return np.unique(vertices, axis=0)


def _box_ious(predicted, target):
    intersection = np.maximum(
        np.minimum(predicted[..., 1, :], target[..., 1, :])
        - np.maximum(predicted[..., 0, :], target[..., 0, :]), 0,
    ).prod(axis=-1)
    union = ((predicted[..., 1, :] - predicted[..., 0, :]).prod(axis=-1)
             + (target[..., 1, :] - target[..., 0, :]).prod(axis=-1) - intersection)
    # Keep the same object set for every candidate, including degenerate boxes.
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


class _BoxObjective:
    """Centered, normalized geometry; parameters are rotvec, log(s), delta."""

    def __init__(self, hulls, target_bounds, source_center, target_center, length,
                 config, device=None):
        self.source_center = source_center
        self.target_center = target_center
        self.length = length
        self.hulls = [(h - source_center) / length for h in hulls]
        self.points = np.concatenate(self.hulls)
        self.offsets = np.r_[0, np.cumsum([len(h) for h in hulls])[:-1]]
        self.target = (target_bounds - target_center) / length
        self.batch_size = config.batch_size
        self.cache = OrderedDict()
        self.evaluations = 0
        self.rotation_evaluations = 0
        self.backend = "cpu"
        self.torch = self.gpu_points = None
        max_vertices = max(map(len, hulls))
        padded_count = len(hulls) * max_vertices
        # Small meshes are faster on CPU than repeated CUDA launches/copies.
        if config.backend == "cuda" or (config.backend == "auto" and padded_count >= 8192
                                         and str(device).startswith("cuda")):
            import torch
            if not torch.cuda.is_available():
                if config.backend == "cuda":
                    raise RuntimeError("alignment.backend=cuda requires an available CUDA device")
            else:
                device = torch.device(device if str(device).startswith("cuda") else "cuda")
                self.torch = torch
                self.backend = str(device)
                # Repeating a real vertex preserves extrema without a mask.
                padded = np.stack([np.concatenate((h, np.repeat(h[:1], max_vertices - len(h), axis=0)))
                                   for h in self.hulls]).astype(np.float32)
                self.gpu_points = torch.as_tensor(padded, device=device)
        # Limit transformed temporary arrays to roughly 32 MiB per batch.
        count = padded_count if self.gpu_points is not None else len(self.points)
        self.batch_size = min(self.batch_size, max(1, (32 * 1024**2) // (count * 3 * 8)))

    def cpu(self):
        self.backend = "cpu"
        self.gpu_points = self.torch = None
        self.cache.clear()

    def rotated_bounds(self, rotvecs):
        unique, inverse = np.unique(np.atleast_2d(rotvecs), axis=0, return_inverse=True)
        keys = [r.tobytes() for r in unique]
        values = [self.cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(values) if v is None]
        for offset in range(0, len(missing), self.batch_size):
            ids = missing[offset:offset + self.batch_size]
            matrices = Rotation.from_rotvec(unique[ids]).as_matrix()
            self.rotation_evaluations += len(ids)
            if self.gpu_points is None:
                rotated = np.matmul(self.points[None], matrices.transpose(0, 2, 1))
                lower = np.minimum.reduceat(rotated, self.offsets, axis=1)
                upper = np.maximum.reduceat(rotated, self.offsets, axis=1)
                bounds = np.stack((lower, upper), axis=2)
            else:
                torch = self.torch
                with torch.inference_mode():
                    matrices = torch.as_tensor(matrices, device=self.gpu_points.device, dtype=torch.float32)
                    rotated = torch.einsum("nvj,bkj->bnvk", self.gpu_points, matrices)
                    bounds = torch.stack((rotated.amin(dim=2), rotated.amax(dim=2)), dim=2).cpu().numpy()
            for i, bound in zip(ids, bounds):
                values[i] = np.asarray(bound, dtype=np.float64)
                self.cache[keys[i]] = values[i]
                if len(self.cache) > 256:
                    self.cache.popitem(last=False)
        return np.asarray(values)[inverse]

    def bounds(self, parameters):
        parameters = np.atleast_2d(parameters)
        return (self.rotated_bounds(parameters[:, :3]) * np.exp(parameters[:, 3, None, None, None])
                + parameters[:, None, None, 4:7])

    def scores(self, parameters):
        parameters = np.atleast_2d(parameters)
        self.evaluations += len(parameters)
        return _box_ious(self.bounds(parameters), self.target).mean(axis=-1)

    def matrix(self, parameters):
        matrix = np.eye(4)
        matrix[:3, :3] = np.exp(parameters[3]) * Rotation.from_rotvec(parameters[:3]).as_matrix()
        matrix[:3, 3] = (self.target_center + self.length * parameters[4:7]
                         - matrix[:3, :3] @ self.source_center)
        return matrix


def _center_fit(source, target):
    """Equal-object least squares is only an initializer for the IoU search."""
    p, q = source - source.mean(axis=0), target - target.mean(axis=0)
    denominator = np.square(p).sum()
    if denominator < 1e-15:
        return np.eye(3), 1.0
    u, singular, vt = np.linalg.svd(q.T @ p)
    correction = np.array([1., 1., np.linalg.det(u @ vt)])
    return (u * correction) @ vt, float(singular @ correction / denominator)


def _initial_parameters(objective, predicted, target, config, rng):
    rotations = [np.eye(3)]
    candidates = []
    for p, q in ((np.array([m.centroid for m in predicted]), np.array([m.centroid for m in target])),
                 (np.array([m.bounds.mean(axis=0) for m in predicted]),
                  np.array([m.bounds.mean(axis=0) for m in target]))):
        rotation, scale = _center_fit(p, q)
        rotations.append(rotation)
        scale = np.clip(scale, config.scale_min, config.scale_max)
        delta = ((q.mean(axis=0) - objective.target_center)
                 - scale * rotation @ (p.mean(axis=0) - objective.source_center)) / objective.length
        candidates.append(np.r_[Rotation.from_matrix(rotation).as_rotvec(), np.log(scale), delta])
    # Proper signed axis permutations supply large-angle starts, including
    # upright yaw hypotheses. All candidates still transform the whole scene.
    for perm in permutations(range(3)):
        for signs in product((-1., 1.), repeat=3):
            rotation = np.eye(3)[list(perm)] * np.asarray(signs)[:, None]
            if np.linalg.det(rotation) > 0:
                rotations.append(rotation)
    rotations.extend(Rotation.random(8, random_state=rng).as_matrix())
    rotvecs = Rotation.from_matrix(np.asarray(rotations)).as_rotvec()
    bounds = objective.rotated_bounds(rotvecs)
    target_extents = objective.target[:, 1] - objective.target[:, 0]
    target_centers = objective.target.mean(axis=1)
    for rotvec, bound in zip(rotvecs, bounds):
        extents = bound[:, 1] - bound[:, 0]
        valid = (extents > 1e-12) & (target_extents > 1e-12)
        ratios = np.log(target_extents[valid] / extents[valid])
        log_scale = np.clip(np.median(ratios) if len(ratios) else 0.,
                            np.log(config.scale_min), np.log(config.scale_max))
        shifts = target_centers - np.exp(log_scale) * bound.mean(axis=1)
        for delta in (shifts.mean(axis=0), np.median(shifts, axis=0)):
            candidates.append(np.r_[rotvec, log_scale, delta])
    candidates = np.asarray(candidates)
    # A few object-center anchor hypotheses help when many boxes start apart.
    # They are alternative SHARED translations, never individual corrections.
    best = np.argsort(-objective.scores(candidates), kind="stable")[:3]
    anchors = []
    for index in best:
        theta = candidates[index]
        shifted = objective.bounds(theta)[0].mean(axis=1)
        for delta in target_centers - shifted:
            anchor = theta.copy()
            anchor[4:7] += delta
            anchors.append(anchor)
    return np.vstack((candidates, anchors))


def _polish(objective, initial, lower, upper, iterations):
    """Batched coordinate/pattern search; the last three parameters translate."""
    current = initial.copy()
    score = objective.scores(current)[0]
    step = np.full_like(current, .04)
    step[-3:] = .05
    direction = np.zeros_like(current)
    for _ in range(iterations):
        neighbours = np.concatenate((current + np.diag(step), current - np.diag(step),
                                     (current + direction)[None]))
        neighbours = np.clip(neighbours, lower, upper)
        scores = objective.scores(neighbours)
        best = int(np.argmax(scores))
        if scores[best] > score + 1e-10:
            direction = neighbours[best] - current
            current, score = neighbours[best], scores[best]
        else:
            step *= .5
            direction[:] = 0
            if step.max() < 2e-5:
                break
    return current



class _ScaleTranslationObjective:
    """Four parameters: log uniform scale, then normalized XYZ translation."""

    def __init__(self, source_bounds, target_bounds, source_center, target_center,
                 length, config, device=None):
        self.source_center, self.target_center = source_center, target_center
        self.length = length
        self.source = (source_bounds - source_center) / length
        self.target = (target_bounds - target_center) / length
        self.evaluations = 0
        self.backend = "cpu"
        self.torch = self.gpu_source = self.gpu_target = None
        # A few object bounds are much faster in NumPy than CUDA kernel launches.
        if config.backend == "cuda" or (config.backend == "auto" and len(source_bounds) >= 4096
                                         and str(device).startswith("cuda")):
            import torch
            if not torch.cuda.is_available():
                if config.backend == "cuda":
                    raise RuntimeError("alignment.backend=cuda requires an available CUDA device")
            else:
                device = torch.device(device if str(device).startswith("cuda") else "cuda")
                self.torch = torch
                self.backend = str(device)
                self.gpu_source = torch.as_tensor(self.source, device=device, dtype=torch.float64)
                self.gpu_target = torch.as_tensor(self.target, device=device, dtype=torch.float64)
        self.batch_size = min(config.batch_size, max(1, (32 * 1024**2) // (len(source_bounds) * 6 * 8)))

    def cpu(self):
        self.backend = "cpu"
        self.torch = self.gpu_source = self.gpu_target = None

    def bounds(self, parameters):
        parameters = np.atleast_2d(parameters)
        return self.source[None] * np.exp(parameters[:, 0, None, None, None]) + parameters[:, None, None, 1:4]

    def scores(self, parameters):
        parameters = np.atleast_2d(parameters)
        self.evaluations += len(parameters)
        scores = []
        for start in range(0, len(parameters), self.batch_size):
            batch = parameters[start:start + self.batch_size]
            if self.torch is None:
                scores.append(_box_ious(self.bounds(batch), self.target).mean(axis=-1))
            else:
                torch = self.torch
                with torch.inference_mode():
                    theta = torch.as_tensor(batch, dtype=torch.float64, device=self.gpu_source.device)
                    bounds = self.gpu_source[None] * theta[:, 0, None, None, None].exp() + theta[:, None, None, 1:4]
                    target = self.gpu_target
                    intersection = (torch.minimum(bounds[..., 1, :], target[None, :, 1]) -
                                    torch.maximum(bounds[..., 0, :], target[None, :, 0])).clamp_min(0).prod(-1)
                    union = ((bounds[..., 1, :] - bounds[..., 0, :]).prod(-1) +
                             (target[:, 1] - target[:, 0]).prod(-1) - intersection)
                    iou = torch.where(union > 0, intersection / union.clamp_min(torch.finfo(union.dtype).tiny), 0.)
                    scores.append(iou.mean(-1).cpu().numpy())
        return np.concatenate(scores)

    def matrix(self, parameters):
        scale = np.exp(parameters[0])
        matrix = np.eye(4)
        matrix[:3, :3] = scale * np.eye(3)
        matrix[:3, 3] = self.target_center + self.length * parameters[1:4] - scale * self.source_center
        return matrix


def _scale_translation_initial_parameters(objective, config):
    source, target = objective.source, objective.target
    pe, qe = source[:, 1] - source[:, 0], target[:, 1] - target[:, 0]
    p, q = source.mean(axis=1), target.mean(axis=1)
    lower, upper = np.log(config.scale_min), np.log(config.scale_max)
    valid = (pe > 1e-12) & (qe > 1e-12)
    logs = [0.]
    if valid.any():
        logs.append(float(np.median(np.log(qe[valid] / pe[valid]))))
    denominator = np.square(p - p.mean(0)).sum()
    if denominator > 1e-15:
        scale = np.sum((p - p.mean(0)) * (q - q.mean(0))) / denominator
        logs.append(float(np.log(np.clip(scale, config.scale_min, config.scale_max))))
    # Broad scale starts are cheap because each hypothesis uses only six bounds
    # per object; shifts/anchors below always move the entire scene together.
    logs = np.unique(np.clip(np.r_[logs, np.linspace(lower, upper, 17)], lower, upper))
    candidates = []
    for log_scale in logs:
        shifts = q - np.exp(log_scale) * p
        for delta in (shifts.mean(0), np.median(shifts, axis=0)):
            candidates.append(np.r_[log_scale, delta])
    candidates = np.asarray(candidates)
    anchors = []
    for index in np.argsort(-objective.scores(candidates), kind="stable")[:3]:
        theta = candidates[index]
        for shift in q - objective.bounds(theta)[0].mean(axis=1):
            anchor = theta.copy()
            anchor[1:4] += shift
            anchors.append(anchor)
    return np.vstack((candidates, anchors))


def fit_scene_alignment(predicted, target, config: AlignmentConfig, *, seed: int, device=None,
                        initial_transform=None):
    """Fit x_aligned = s*x_predicted + t, with one positive scale for the scene."""
    started = time.perf_counter()
    if config.transform != "scale_translation":
        raise ValueError("scene alignment only supports scale_translation; rotation is fixed")
    if not predicted or len(predicted) != len(target):
        raise ValueError("alignment requires nonempty, equally sized matched mesh lists")
    target_bounds = np.asarray([m.bounds for m in target], dtype=np.float64)
    source_bounds = np.asarray([m.bounds for m in predicted], dtype=np.float64)
    if not np.isfinite(source_bounds).all() or not np.isfinite(target_bounds).all():
        raise ValueError("alignment requires finite mesh bounds")
    source_center = source_bounds.mean(axis=1).mean(axis=0)
    target_center = target_bounds.mean(axis=1).mean(axis=0)
    length = float(np.median(np.linalg.norm(target_bounds[:, 1] - target_bounds[:, 0], axis=1)))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("alignment target geometry has no finite spatial extent")
    vertex_count = sum(len(m.vertices) for m in predicted)
    objective = _ScaleTranslationObjective(source_bounds, target_bounds, source_center,
                                          target_center, length, config, device)
    bounds_seconds = time.perf_counter() - started
    backend = objective.backend
    rng = np.random.default_rng(np.random.SeedSequence([seed, 37]))
    identity = np.r_[0., (source_center - target_center) / length]
    initial = np.vstack((identity, _scale_translation_initial_parameters(objective, config)))
    if initial_transform is not None:
        candidate = np.asarray(initial_transform, dtype=np.float64)
        if (candidate.shape != (4, 4) or not np.isfinite(candidate).all()
                or not np.allclose(candidate[3], [0., 0., 0., 1.])):
            raise ValueError("initial_transform must be a finite homogeneous 4x4 matrix")
        scale = float(candidate[0, 0])
        if (not config.scale_min <= scale <= config.scale_max
                or not np.allclose(candidate[:3, :3], scale * np.eye(3))):
            raise ValueError("initial_transform must be uniform scale/translation within scale bounds")
        shift = (candidate[:3, 3] + scale * source_center - target_center) / length
        prior = np.r_[np.log(scale), shift]
        initial = np.vstack((initial, prior))
    scores = objective.scores(initial)
    order = np.argsort(-scores, kind="stable")
    initialized = time.perf_counter()
    finalists = [identity, *initial[order[:config.polish_starts]]]
    if initial_transform is not None:
        finalists.append(prior)
    iterations = 0
    span = max(2., float(np.ptp(objective.target.mean(axis=1), axis=0).max()))
    lower = np.r_[np.log(config.scale_min), [-span] * 3]
    upper = np.r_[np.log(config.scale_max), [span] * 3]
    if scores[order[0]] < 1. - 1e-6:
        population = initial[order[np.arange(config.population) % len(order)]].copy()
        elite_count = min(len(initial), max(4, config.population // 3))
        population[elite_count:] = initial[order[np.arange(config.population - elite_count) % min(8, len(order))]]
        population[elite_count:] += rng.normal(size=population[elite_count:].shape) * [.12, .2, .2, .2]
        population = np.clip(population, lower, upper)
        result = differential_evolution(
            lambda x: -objective.scores(x.T), list(zip(lower, upper)), init=population,
            maxiter=config.iterations, tol=1e-5, atol=1e-7, seed=rng,
            vectorized=True, updating="deferred", polish=False, workers=1,
        )
        iterations = int(result.nit)
        ranked = np.vstack((initial[order[:config.polish_starts]], result.population))
        ranked = ranked[np.argsort(-objective.scores(ranked), kind="stable")]
        starts = []
        for candidate in ranked:
            if not starts or all(np.linalg.norm(candidate - other) > .02 for other in starts):
                starts.append(candidate)
            if len(starts) >= config.polish_starts:
                break
        finalists.extend(ranked[:config.polish_starts])
        for candidate in starts:
            finalists.append(_polish(objective, candidate, lower, upper, config.polish_iterations))
    searched = time.perf_counter()
    objective.cpu()
    finalists = np.asarray(finalists)
    best = finalists[int(np.argmax(objective.scores(finalists)))]
    if objective.scores(best)[0] < 1. - 1e-10:
        polished = _polish(objective, best, lower, upper, config.polish_iterations)
        if objective.scores(polished)[0] > objective.scores(best)[0]:
            best = polished
    matrix = objective.matrix(best)
    transformed = [np.asarray(m.vertices) @ matrix[:3, :3].T + matrix[:3, 3] for m in predicted]
    aligned_bounds = np.array([[v.min(axis=0), v.max(axis=0)] for v in transformed])
    before = _box_ious(source_bounds, target_bounds)
    after = _box_ious(aligned_bounds, target_bounds)
    if after.mean() <= before.mean():
        matrix, after = np.eye(4), before.copy()
    return matrix, {
        "method": METHOD, "description": DESCRIPTION,
        "transform": "scale_translation", "scope": "one shared transform for the entire predicted scene",
        "objective": "unweighted mean of fixed matched-object 3D AABB IoUs; zero union contributes zero",
        "uses_gt": True, "object_count": len(predicted), "degrees_of_freedom": 4,
        "zero_union_iou": 0.0, "rotation_fixed": True, "rotation_matrix": np.eye(3).tolist(),
        "scale": float(matrix[0, 0]), "translation": matrix[:3, 3].tolist(),
        "predicted_world_to_gt_world": matrix.tolist(),
        "iou_b_before": float(before.mean()), "iou_b_after": float(after.mean()),
        "object_iou_b_before": before.tolist(), "object_iou_b_after": after.tolist(),
        "backend": backend, "final_verification": "float64 full mesh vertices on CPU",
        "source_vertex_count": vertex_count, "hull_vertex_count": 0,
        "candidate_evaluations": objective.evaluations, "rotation_evaluations": 0,
        "iterations": iterations, "config": asdict(config), "seed": int(seed),
        "search_bounds": {"lower": lower.tolist(), "upper": upper.tolist(),
                          "parameters": "log uniform scale, centered translation XYZ / length",
                          "source_center": source_center.tolist(), "target_center": target_center.tolist(),
                          "length": length},
        "global_optimum_certified": False, "optimization_seconds": time.perf_counter() - started,
        "timing_seconds": {"bounds": bounds_seconds,
                           "initialization": initialized - started - bounds_seconds,
                           "search": searched - initialized,
                           "verification": time.perf_counter() - searched},
    }
