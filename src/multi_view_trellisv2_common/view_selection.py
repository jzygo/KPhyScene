"""Region clustering and quality-rank sampling shared by training and inference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from .taxonomy import is_semantic_background_category
from .view_features import Features, read_features


@dataclass(frozen=True)
class Config:
    min_area: float = .0015
    relative_salience: float = .015
    area_cap: float = .12
    spatial_cell: float = .20
    spatial_blur: float = .30
    region_distance: float = .60
    min_object_overlap: float = .20
    min_spatial_overlap: float = .20
    spatial_weight: float = .35

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Configuration values must be finite")
        for name in ("min_area", "relative_salience", "area_cap", "region_distance", "min_object_overlap", "min_spatial_overlap", "spatial_weight"):
            if not 0 <= getattr(self,name) <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if self.region_distance in (0,1) or self.spatial_cell <= 0 or self.spatial_blur <= 0:
            raise ValueError("Invalid clustering/sampling scale")


@dataclass
class Analysis:
    config: Config
    salience: np.ndarray
    object_overlap: np.ndarray
    spatial_overlap: np.ndarray
    distance: np.ndarray
    labels: np.ndarray
    clusters: list[list[int]]
    quality: np.ndarray
    components: dict
    focus: np.ndarray
    spatial_available: np.ndarray


def histogram_overlap(hist):
    result = np.empty((len(hist), len(hist)))
    for i in range(len(hist)):
        result[i] = np.minimum(hist[i], hist).sum(-1)
    return result


def partition(distance, threshold):
    """Complete linkage limits the *worst pair*; it cannot chain two regions."""
    if len(distance) == 1:
        return [[0]]
    tree = linkage(squareform(distance, checks=True), method="complete", optimal_ordering=False)
    raw = fcluster(tree, t=threshold, criterion="distance")
    groups = [np.flatnonzero(raw==k).tolist() for k in np.unique(raw)]
    return sorted(groups,key=lambda g:(-len(g),g[0]))


def analyze(f: Features, config=Config()) -> Analysis:
    n = len(f.frames)
    threshold = np.maximum(config.min_area, f.area.sum(1,keepdims=True)*config.relative_salience)
    salience = np.where(f.area >= threshold, np.sqrt(np.minimum(f.area,config.area_cap))*(.65+.35*f.central), 0.)
    salience /= np.maximum(salience.sum(1,keepdims=True),1e-12)
    obj = histogram_overlap(salience)
    focus = np.full((n,3), np.nan)
    spatial = np.full((n,n),np.nan)
    available = np.array([len(p)>0 and v>=.8 for p,v in zip(f.points,f.depth_valid)])
    if available.any():
        all_points = np.concatenate([p for p,a in zip(f.points,available) if a])
        low, high = np.quantile(all_points[:,:2],[.002,.998],axis=0)
        cell = max(config.spatial_cell,float(np.max(high-low))/192)
        low -= 3*config.spatial_blur
        shape = np.maximum(2, np.ceil((high+3*config.spatial_blur-low)/cell).astype(int)+1)
        footprints = []
        for i,(points,pids) in enumerate(zip(f.points,f.point_ids)):
            hist = np.zeros(shape)
            if available[i]:
                id_to_weight = dict(zip(map(int,f.ids),salience[i]))
                unique,counts = np.unique(pids,return_counts=True)
                per_point = {int(mid):id_to_weight.get(int(mid),0)/count for mid,count in zip(unique,counts)}
                weights = np.array([per_point[int(mid)] for mid in pids])
                if weights.sum()>0:
                    focus[i] = np.average(points,axis=0,weights=weights)
                    coords = np.floor((points[:,:2]-low)/cell).astype(int)
                    keep = ((coords>=0)&(coords<shape)).all(1)
                    np.add.at(hist,(coords[keep,0],coords[keep,1]),weights[keep])
                    hist = gaussian_filter(hist,config.spatial_blur/cell)
            hist /= max(hist.sum(),1e-12)
            footprints.append(hist.ravel())
        spatial = histogram_overlap(np.array(footprints))
        available &= np.isfinite(focus).all(1)
        spatial[~(available[:,None]&available[None,:])] = np.nan
    effective_spatial = np.where(np.isfinite(spatial), spatial, obj)
    distance = (1-config.spatial_weight)*(1-obj)+config.spatial_weight*(1-effective_spatial)
    # Hard semantic and spatial overlap guards survive parameter sweeps.
    veto = (obj < config.min_object_overlap) | (effective_spatial < config.min_spatial_overlap)
    distance[veto] = 1.
    distance = np.clip((distance+distance.T)/2,0,1)
    np.fill_diagonal(distance,0.)
    clusters = partition(distance,config.region_distance)
    labels = np.zeros(n,int)
    quality = np.zeros(n)
    components = {name:np.zeros(n) for name in ("detail","completeness","separation","relative_detail","framing","pitch","exposure")}
    for k,group in enumerate(clusters):
        labels[group] = k
        area = f.area[group]
        reference = np.quantile(area,.9,axis=0)
        relative = np.sqrt(np.clip(area/np.maximum(reference,1e-12),0,1))
        components["detail"][group] = (salience[group]*np.sqrt(np.clip(area/.012,0,1))).sum(1)
        components["relative_detail"][group] = (salience[group]*relative).sum(1)
        components["completeness"][group] = (salience[group]*f.completeness[group]).sum(1)
        components["separation"][group] = (salience[group]*f.separation[group]).sum(1)
        components["framing"][group] = .7*np.clip(area.sum(1)/.25,0,1)+.3*(salience[group]*f.central[group]).sum(1)
        components["pitch"][group] = f.pitch_score[group]
        components["exposure"][group] = f.exposure[group]
    weights = dict(detail=.27,completeness=.25,separation=.13,relative_detail=.12,framing=.10,pitch=.08,exposure=.05)
    quality = 100*sum(weights[k]*v for k,v in components.items())
    # Only nearly empty views receive a strong multiplicative penalty.
    quality *= np.sqrt(np.clip(f.area.sum(1)/.08,0,1))
    # A good mask cannot make an almost black/white RGB understandable.
    # This gate addresses actual unusable calibration images, not scene layout.
    quality *= np.sqrt(np.clip(f.exposure/.35,0,1))
    quality[salience.sum(1)==0] = 0
    return Analysis(config,salience,obj,spatial,distance,labels,clusters,quality,components,focus,available)



def sample_ranked_views(quality, group, max_views, rng) -> list[int]:
    """Draw without replacement, retaining the group's original quality ranks."""
    remaining = list(group)
    weights = rankdata(quality[remaining], method="average")
    selected = []
    for _ in range(min(max_views, len(remaining))):
        pos = int(rng.choice(len(remaining), p=weights / weights.sum()))
        selected.append(remaining.pop(pos))
        weights = np.delete(weights, pos)
    return selected


def sample(a: Analysis, max_views: int, seed: int) -> dict:
    """Draw one region by median quality rank, then views by fixed quality ranks.

    Descending unique qualities receive weights N, ..., 1; ties share the
    average rank. Within-region sampling removes the selected view and
    renormalizes the remaining original weights, without reranking.
    """
    if max_views < 1:
        raise ValueError("max_views must be positive")
    rng = np.random.default_rng(seed)
    medians = np.array([np.median(a.quality[group]) for group in a.clusters])
    probabilities = rankdata(medians, method="average")
    probabilities /= probabilities.sum()
    cluster_id = int(rng.choice(len(a.clusters), p=probabilities))
    selected = sample_ranked_views(a.quality, a.clusters[cluster_id], max_views, rng)
    return {
        "strategy": "region_quality_linear_rank_v1",
        "seed": int(seed),
        "max_views": int(max_views),
        "cluster_id": cluster_id,
        "cluster_sizes": [len(group) for group in a.clusters],
        "cluster_quality_medians": medians.tolist(),
        "cluster_probabilities": probabilities.tolist(),
        "positions": selected,
    }


def _read_art_view_analysis(scene, cache_dir):
    """Read the existing foreground-v2 cache without creating or updating files."""
    native = scene.get("source") or {}
    if not native.get("scene") or not native.get("cameras"):
        return None
    try:
        key = hashlib.sha256(json.dumps([
            "region_quality_linear_rank_foreground_v2",
            [(str(p), Path(p).stat().st_mtime_ns)
             for p in (native["scene"], native["cameras"])],
            asdict(Config()),
        ], sort_keys=True).encode()).hexdigest()
        cached = json.loads((Path(cache_dir).expanduser() / f"{key}.json").read_text())
    except FileNotFoundError:
        return None
    return SimpleNamespace(clusters=cached["clusters"], quality=np.asarray(cached["quality"]))


def select_scene_views(
    scene: dict, max_views: int, seed: int, *, workers: int = 4,
    source=None, use_metric_depth: bool = True,
    sampler: Callable[[Analysis, int, int], dict] = sample,
    art_view_analysis_cache_dir: str | Path | None = None,
) -> dict:
    """Analyze views once, then let the sampler choose source view IDs.

    The default sampler draws from one region; max_views is an upper bound.
    A supplied source implements load_rgb/load_instance_id/load_metric_depth.
    Without metric depth, clustering uses foreground object overlap only.
    Native Art foreground-v2 analyses can be reused read-only; a miss follows
    the original computation path and never writes to the shared cache.
    """
    if max_views < 1:
        raise ValueError("max_views must be positive")
    analysis = None
    if (art_view_analysis_cache_dir and scene.get("subset") == "art"
            and use_metric_depth and sampler is sample):
        analysis = _read_art_view_analysis(scene, art_view_analysis_cache_dir)
    if analysis is None:
        foreground_ids = [
            int(obj["mask_id"]) for obj in scene["objects"]
            if int(obj["mask_id"]) > 0 and not obj.get("is_background")
            and not is_semantic_background_category(obj.get("category"))
        ]
        features = read_features(
            Path(scene.get("_dtt_root") or scene.get("scene_root") or "."),
            scene, foreground_ids, workers=workers, source=source, use_depth=use_metric_depth,
        )
        analysis = analyze(features)
        frames = features.frames
    else:
        frames = sorted(scene["frames"], key=lambda f: int(f["view_index"]))
    result = sampler(analysis, max_views, seed)
    positions = result.pop("positions")
    result["view_indices"] = [int(frames[i]["view_index"]) for i in positions]
    result["view_quality"] = [float(analysis.quality[i]) for i in positions]
    return result
