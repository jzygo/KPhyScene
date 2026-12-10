"""Find an exterior thin panel attached to a broad enclosure."""

import numpy as np

from .mesh_cut import vertex_components


def _surface_axes(normals, area, rng):
    samples = normals[rng.choice(len(area), min(30000, len(area)), p=area / area.sum())]
    candidates = samples[rng.choice(len(samples), min(50, len(samples)), replace=False)]
    ranked = []
    for normal in candidates:
        dots = samples @ normal
        close = np.abs(dots) > 0.984
        if close.sum() >= max(2, min(100, len(samples) // 10)):
            axis = (samples[close] * np.sign(dots[close, None])).mean(axis=0)
            ranked.append((close.mean(), axis / np.linalg.norm(axis)))
    axes = []
    for _, axis in sorted(ranked, key=lambda entry: -entry[0]):
        if all(abs(axis @ old) < 0.92 for old in axes):
            axes.append(axis)
        if len(axes) == 3:
            break
    return axes


def _plane_bins(heights, aligned, area, epsilon):
    bins = (np.floor((heights - heights[aligned].min()) / epsilon)).astype(int).clip(min=0)
    histogram = np.bincount(bins[aligned], weights=area[aligned])
    smoothed = np.convolve(histogram, np.ones(3), mode="same")
    levels = []
    for index in np.argsort(-smoothed):
        if smoothed[index] < smoothed.max() * 0.18:
            break
        if all(abs(index - old) > 4 for old in levels):
            levels.append(int(index))
        if len(levels) == 4:
            break
    return [np.flatnonzero(aligned & (np.abs(bins - level) <= 1)) for level in levels]


def _footprint(triangles, area, patch, basis, rng):
    patch_area = area[patch].sum()
    ids = rng.choice(patch, min(12000, max(3000, len(patch))), p=area[patch] / patch_area)
    uv = rng.random((len(ids), 2))
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    tri = triangles[ids]
    points = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    low, high = np.quantile(points @ basis, [0.04, 0.96], axis=0)
    margin = 0.075 * (high - low)
    return low - margin, high + margin, patch_area


def planar_arm(vertices, faces, triangles, areas, normals):
    rng = np.random.default_rng(2026111306)
    axes = _surface_axes(normals, areas, rng)
    diameter = np.linalg.norm(np.ptp(vertices[faces.ravel()], axis=0))
    total = areas.sum()
    centres = triangles.mean(axis=1)
    best, best_score = None, 0.0
    for normal in axes:
        other = next((axis for axis in axes if abs(axis @ normal) < 0.4),
                     np.eye(3)[np.argmin(np.abs(normal))])
        u = other - normal * (other @ normal)
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(normal, u)))
        aligned = np.abs(normals @ normal) > 0.976
        if aligned.sum() < max(2, min(100, len(faces) // 10)):
            continue
        xy = centres @ basis
        for patch in _plane_bins(centres @ normal, aligned, areas, 0.006 * diameter):
            if len(patch) < max(2, min(30, len(faces) // 50)):
                continue
            low, high, patch_area = _footprint(triangles, areas, patch, basis, rng)
            span = high - low
            if span.min() < 0.25 * span.max() or patch_area < 0.42 * span.prod():
                continue
            excess = np.maximum(np.maximum(low - xy, xy - high), 0).max(axis=1)
            outside = np.flatnonzero(excess > 0.008 * diameter)
            if not 0.035 * total < areas[outside].sum() < 0.60 * total:
                continue
            labels, mass = vertex_components(len(vertices), faces[outside], areas[outside])
            for component, area in enumerate(mass[:4]):
                if not 0.035 * total < area < 0.45 * total:
                    continue
                ids = outside[labels == component]
                weights = areas[ids]
                reach = np.average(excess[ids], weights=weights)
                if reach < 0.03 * diameter:
                    continue
                points = centres[ids]
                delta = points - np.average(points, axis=0, weights=weights)
                eig = np.linalg.eigvalsh((delta.T * weights) @ delta / area)
                thinness = np.sqrt(max(eig[0], 0) / max(eig[1], 1e-20))
                score = area * reach * (1 - thinness / 0.25)
                if thinness <= 0.18 and score > best_score:
                    mask = np.zeros(len(faces), dtype=bool)
                    mask[ids] = True
                    # Already disconnected exterior geometry needs no cut.
                    if np.intersect1d(faces[mask], faces[~mask]).size:
                        best, best_score = mask, score
    return best
