"""Scene indexing, camera selection and geometric token construction.

The reader intentionally keeps the exporter contract visible here.  Positions
in ``bbox_9dof_dataset_z_up`` are scene coordinates; they are multiplied by
``scene.units_in_meters`` and converted to the first OpenCV camera frame before
the DA3 gauge alignment.  They are never treated as native VGGT units.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

# Re-export legacy imports while common owns the implementation.
from multi_view_trellisv2_common.coordinate_adapter import compile_first_camera_targets
from multi_view_trellisv2_common.scene_index import SceneEntry, SceneIndex
from multi_view_trellisv2_common.scene_io import FrameSource as _FrameSource, load_indexed_scene
from multi_view_trellisv2_common.taxonomy import is_semantic_background_category
from multi_view_trellisv2_stage1.geometry import (
    Y_UP_TO_Z_UP,
    gt_first_to_da3_first,
    load_mesh_arrays,
    transform_points,
)

from .config import DepthToTranslationConfig
from .vision import transform_anchor_points_to_cameras


def _normalize_background_record(item: dict[str, Any]) -> dict[str, Any]:
    """Apply the effective background policy to one object record.

    ``is_background`` is the exporter-provided decision.  The semantic
    interception vocabulary is a later, stricter override: a matching
    category is promoted to background and must then follow the exact same
    path as an object exported with ``is_background=true``.
    """

    normalized = dict(item)
    normalized["is_background"] = bool(item.get("is_background"))
    if is_semantic_background_category(item.get("category")):
        normalized["is_background"] = True
    return normalized


def _normalize_background_registry(
    registry: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return object records with one authoritative background label."""

    return [_normalize_background_record(item) for item in registry]


def filter_boundary_background_mask_ids(
    masks: Iterable[np.ndarray],
    foreground_ids: Iterable[int],
) -> set[int]:
    """Return true-mask instances that should be merged into background.

    This is the ground-truth-mask counterpart of Stage1's second query
    filter (``filter_boundary_background_queries``).  An instance is treated
    as background when it is visible and touches an image boundary in every
    view in which it is visible.  Mask area is intentionally not considered:
    a boundary-touching object is filtered regardless of whether it is the
    largest mask in a view.  The comparison is made only among the supplied
    foreground IDs; exporter-declared background pixels are not candidates.
    """

    candidate_ids = tuple(sorted({int(mask_id) for mask_id in foreground_ids}))
    if not candidate_ids:
        return set()
    mask_list = [np.asarray(mask) for mask in masks]
    if not mask_list:
        return set()
    for mask in mask_list:
        if mask.ndim != 2:
            raise ValueError(
                "instance masks must have shape [height,width], "
                f"got {tuple(mask.shape)}"
            )

    # Keep the small per-view bookkeeping on the host.  The masks are already
    # loaded as NumPy arrays for view selection and no DA3 tensor is needed
    # for this deterministic policy.
    areas: list[dict[int, int]] = []
    touches: list[dict[int, bool]] = []
    for mask in mask_list:
        if 0 in mask.shape:
            areas.append({})
            touches.append({})
            continue
        view_areas: dict[int, int] = {}
        view_touches: dict[int, bool] = {}
        for mask_id in candidate_ids:
            object_mask = mask == mask_id
            area = int(np.count_nonzero(object_mask))
            if area == 0:
                continue
            view_areas[mask_id] = area
            view_touches[mask_id] = bool(
                object_mask[0, :].any()
                or object_mask[-1, :].any()
                or object_mask[:, 0].any()
                or object_mask[:, -1].any()
            )
        areas.append(view_areas)
        touches.append(view_touches)

    filtered: set[int] = set()
    for mask_id in candidate_ids:
        visible_views = [
            view_index
            for view_index, view_areas in enumerate(areas)
            if mask_id in view_areas
        ]
        if not visible_views:
            continue
        boundary_in_all_visible = all(
            touches[view_index].get(mask_id, False)
            for view_index in visible_views
        )
        if boundary_in_all_visible:
            filtered.add(mask_id)
    return filtered


class EmptyObservationError(RuntimeError):
    """The selected views have no usable foreground depth observation."""


@dataclass
class ObjectGeometry:
    mask_id: int
    object_id: str
    category: str | None
    is_background: bool
    points_raw: torch.Tensor
    points_normalized: torch.Tensor
    pc_center: torch.Tensor
    pc_scale: torch.Tensor
    raw_point_count: int
    target_center_local: torch.Tensor
    target_log_scale: torch.Tensor
    target_valid: bool
    target_scale_valid: bool
    tokens: torch.Tensor
    anchor_points_first: torch.Tensor
    anchor_points_camera: torch.Tensor  # [V,1024,3]
    anchor_visual_mean: torch.Tensor
    anchor_visual_variance: torch.Tensor
    anchor_visible: torch.Tensor
    anchor_visual_views: torch.Tensor
    # Number of points remaining after the pre-FPS outlier filter.  A default
    # keeps hand-built diagnostic samples from older checkpoints compatible.
    filtered_point_count: int = 0


@dataclass
class SceneSample:
    scene_id: str
    subset: str
    view_indices: tuple[int, ...]
    object_mask_ids: torch.Tensor
    object_is_background: torch.Tensor
    tokens: torch.Tensor  # [N,1091,32]: metadata + 1024 geometry slots + 64 registers
    target_centers: torch.Tensor  # [N,3]
    target_log_scales: torch.Tensor  # [N,1], complete-object -> canonical-cube multiplier
    target_valid: torch.Tensor  # [N]
    target_scale_valid: torch.Tensor  # [N]
    pc_centers: torch.Tensor  # [N,3], preserved before normalisation
    pc_log_scales: torch.Tensor  # [N,1], preserved before normalisation
    observation_metadata: torch.Tensor  # [N,4], DA3-scale-invariant scene metadata
    anchor_geometry: torch.Tensor  # [N,1024,32], VecSetX vectors
    anchor_points_first: torch.Tensor  # [N,1024,3], DA3 first-camera coordinates
    anchor_points_camera: torch.Tensor  # [N,V,1024,3], each camera frame
    anchor_visual_mean: torch.Tensor  # [N,1024,1024], DINOv3 visible-view mean
    anchor_visual_variance: torch.Tensor  # [N,1024,1024], visible-view variance
    anchor_visible: torch.Tensor  # [N,V,1024]
    anchor_visual_views: torch.Tensor  # [N,1024,V,1024], fp16 view features
    objects: list[ObjectGeometry] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict, repr=False)


_DEPTH_OUTLIER_BOUNDARY_QUANTILE = 1.0e-3
_DEPTH_OUTLIER_MIN_NEIGHBORS = 16
_DEPTH_OUTLIER_MIN_INPUT_POINTS = 1024
_DEPTH_OUTLIER_VOXEL_RESOLUTION = 128


def _remove_depth_point_cloud_outliers(points: torch.Tensor) -> torch.Tensor:
    """Remove isolated points from an unprojected depth cloud.

    The depth raster can contain isolated bad pixels that become spatial
    outliers after multi-view unprojection.  This dependency-free voxel
    neighborhood filter is the same conservative implementation used by the
    Stage1 depth-evidence path.  Small clouds are left untouched because a
    neighborhood density test is not meaningful at that scale.
    """

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape [N,3], got {tuple(points.shape)}")
    finite = torch.isfinite(points).all(dim=-1)
    points = points[finite].detach().float()
    point_count = int(points.shape[0])
    if point_count < _DEPTH_OUTLIER_MIN_INPUT_POINTS:
        return points

    quantile = _DEPTH_OUTLIER_BOUNDARY_QUANTILE
    quantiles = torch.tensor((quantile, 1.0 - quantile), device=points.device)
    low, high = torch.quantile(points, quantiles, dim=0)
    span = (high - low).clamp_min(torch.finfo(points.dtype).eps)
    resolution = min(
        _DEPTH_OUTLIER_VOXEL_RESOLUTION,
        max(16, int(round(point_count ** (1.0 / 3.0) * 2.0))),
    )
    voxel = torch.floor((points - low) / span * resolution).to(dtype=torch.long)
    inside = (voxel >= 0).all(dim=-1) & (voxel < resolution).all(dim=-1)
    clipped = voxel.clamp(0, resolution - 1)
    linear = (
        clipped[:, 0] * resolution * resolution
        + clipped[:, 1] * resolution
        + clipped[:, 2]
    )
    occupancy = torch.bincount(
        linear, minlength=resolution * resolution * resolution
    ).reshape(resolution, resolution, resolution)
    neighborhood = torch.zeros_like(occupancy)
    for delta_x in (-1, 0, 1):
        for delta_y in (-1, 0, 1):
            for delta_z in (-1, 0, 1):
                source_x = slice(max(0, -delta_x), min(resolution, resolution - delta_x))
                source_y = slice(max(0, -delta_y), min(resolution, resolution - delta_y))
                source_z = slice(max(0, -delta_z), min(resolution, resolution - delta_z))
                target_x = slice(max(0, delta_x), min(resolution, resolution + delta_x))
                target_y = slice(max(0, delta_y), min(resolution, resolution + delta_y))
                target_z = slice(max(0, delta_z), min(resolution, resolution + delta_z))
                neighborhood[target_x, target_y, target_z] += occupancy[
                    source_x, source_y, source_z
                ]
    local_count = neighborhood[clipped[:, 0], clipped[:, 1], clipped[:, 2]]
    keep = inside & (local_count >= _DEPTH_OUTLIER_MIN_NEIGHBORS)
    return points[keep]


def _fps(points: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """Farthest-point sampling with deterministic padding."""
    points = points.float()
    if points.numel() == 0:
        return torch.zeros((count, 3), dtype=torch.float32)
    if points.shape[0] > 65536:
        keep = torch.randperm(points.shape[0], generator=generator)[:65536]
        points = points[keep]
    n = points.shape[0]
    selected = torch.empty((min(count, n),), dtype=torch.long)
    selected[0] = 0
    distances = torch.full((n,), float("inf"), dtype=torch.float32)
    for index in range(1, min(count, n)):
        last = points[selected[index - 1]]
        distances = torch.minimum(distances, ((points - last) ** 2).sum(dim=-1))
        selected[index] = torch.argmax(distances)
    sampled = points[selected]
    if sampled.shape[0] < count:
        sampled = torch.cat((sampled, sampled[:1].expand(count - sampled.shape[0], -1)), dim=0)
    return sampled


def _fps_device(points: torch.Tensor, count: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """FPS on CUDA when torch-cluster is available, otherwise CPU fallback."""
    if device.type != "cuda":
        return _fps(points, count, generator)
    try:
        from torch_cluster import fps as cuda_fps
    except (ImportError, OSError):
        # The reference implementation uses CPU index tensors.  Explicitly
        # move the fallback input to CPU instead of relying on cross-device
        # indexing when torch-cluster is unavailable.
        return _fps(points.detach().cpu(), count, generator).to(device)
    points = points.float()
    if points.numel() == 0:
        return torch.zeros((count, 3), dtype=torch.float32, device=device)
    if points.shape[0] > 65536:
        keep = torch.randperm(points.shape[0], generator=generator)[:65536]
        points = points[keep]
    points = points.to(device, non_blocking=True).contiguous()
    if points.shape[0] < count:
        repeats = (count + points.shape[0] - 1) // points.shape[0]
        return points.repeat(repeats, 1)[:count]
    if points.shape[0] == count:
        return points
    indices = cuda_fps(points, ratio=float(count) / float(points.shape[0]), random_start=False)
    indices = indices[:count]
    if indices.numel() < count:
        indices = torch.cat((indices, indices[:1].expand(count - indices.numel())), dim=0)
    return points[indices]


def _fps_batch_device(
    point_clouds: list[torch.Tensor],
    count: int,
    seeds: list[int],
    device: torch.device,
) -> list[torch.Tensor]:
    """Run FPS for all object clouds in one torch-cluster kernel call.

    ``torch_cluster.fps`` accepts a batch vector and a per-example ratio.
    Calling it once avoids one Python/CUDA launch loop per object while
    preserving the fixed-count padding behavior of ``_fps_device``.
    """
    if len(point_clouds) != len(seeds):
        raise ValueError("point_clouds and seeds must have equal lengths")
    if not point_clouds:
        return []
    if device.type != "cuda":
        return [
            _fps(cloud.detach().cpu(), count, torch.Generator().manual_seed(int(seed)))
            for cloud, seed in zip(point_clouds, seeds)
        ]
    try:
        from torch_cluster import fps as cuda_fps
    except (ImportError, OSError):
        return [
            _fps(cloud.detach().cpu(), count, torch.Generator().manual_seed(int(seed))).to(device)
            for cloud, seed in zip(point_clouds, seeds)
        ]

    fixed: list[torch.Tensor | None] = []
    candidates: list[torch.Tensor] = []
    batch_parts: list[torch.Tensor] = []
    ratios: list[float] = []
    for object_index, (cloud, seed) in enumerate(zip(point_clouds, seeds)):
        cloud = cloud.float().to(device, non_blocking=True).contiguous()
        if cloud.numel() == 0:
            fixed.append(torch.zeros((count, 3), dtype=torch.float32, device=device))
            continue
        if cloud.shape[0] < count:
            repeats = (count + cloud.shape[0] - 1) // cloud.shape[0]
            fixed.append(cloud.repeat(repeats, 1)[:count])
            continue
        if cloud.shape[0] == count:
            fixed.append(cloud)
            continue
        if cloud.shape[0] > 65536:
            generator = torch.Generator(device=device).manual_seed(int(seed))
            keep = torch.randperm(cloud.shape[0], generator=generator, device=device)[:65536]
            cloud = cloud[keep]
        fixed.append(None)
        candidates.append(cloud)
        batch_parts.append(torch.full((cloud.shape[0],), len(candidates) - 1, dtype=torch.long, device=device))
        ratios.append(float(count) / float(cloud.shape[0]))

    if candidates:
        merged = torch.cat(candidates, dim=0)
        batch = torch.cat(batch_parts, dim=0)
        ratio = torch.tensor(ratios, dtype=torch.float32, device=device)
        selected = cuda_fps(merged, batch=batch, ratio=ratio, random_start=False, batch_size=len(candidates))
        selected_batch = batch[selected]
        sampled_by_candidate: list[torch.Tensor] = [torch.empty((0, 3), device=device) for _ in candidates]
        for candidate_index in range(len(candidates)):
            chosen = selected[selected_batch == candidate_index]
            sampled = merged[chosen]
            if sampled.shape[0] < count:
                sampled = torch.cat((sampled, sampled[:1].expand(count - sampled.shape[0], -1)), dim=0)
            sampled_by_candidate[candidate_index] = sampled[:count]
        candidate_index = 0
        for object_index, value in enumerate(fixed):
            if value is None:
                fixed[object_index] = sampled_by_candidate[candidate_index]
                candidate_index += 1
    return [value if value is not None else torch.zeros((count, 3), dtype=torch.float32, device=device) for value in fixed]


def _normalize_points(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a robust local frame from the complete cleaned DA3 cloud.

    The frame is deliberately computed before FPS.  A single DA3 depth
    outlier is removed before this function, so it cannot move the frame merely
    because FPS selected it.
    The returned normalized cloud is not clipped so FPS and raw-space
    diagnostics remain faithful to the observation.  The caller clips only
    the sampled VecSetX points; targets are decoded with the unclipped
    ``center``/``scale`` frame and may legitimately lie outside ``[-1, 1]``.
    """
    if points.numel() == 0:
        return torch.zeros((2048, 3)), torch.zeros(3), torch.ones(())
    points = points.float()
    finite = torch.isfinite(points).all(dim=-1)
    if not bool(finite.all()):
        points = points[finite]
    if points.numel() == 0:
        return torch.zeros((2048, 3)), torch.zeros(3), torch.ones(())
    lower = torch.quantile(points, 0.01, dim=0)
    upper = torch.quantile(points, 0.99, dim=0)
    center = (lower + upper) * 0.5
    scale = ((upper - lower) * 0.5).amax().clamp_min(1e-6)
    return (points - center) / scale, center, scale


def build_target_log_scale(
    complete_points_da3: torch.Tensor,
    target_center_da3: torch.Tensor,
    pc_center: torch.Tensor,
    pc_scale: torch.Tensor,
) -> torch.Tensor:
    """Return the isotropic log scale from the partial-local frame to the cube.

    The transform is intentionally written as the full requested chain rather
    than cancelling ``pc_center`` algebraically:

    ``complete DA3 -> partial-cloud local -> recenter at GT local centre``.

    If ``a = exp(result)``, multiplying the recentered complete object by
    ``a`` places every finite point in ``[-0.5, 0.5]^3`` and makes at least one
    absolute coordinate exactly ``0.5``.  ``a`` is dimensionless and invariant
    to a common change of the DA3 gauge.
    """

    points = torch.as_tensor(complete_points_da3).float()
    center = torch.as_tensor(target_center_da3, device=points.device).float().reshape(3)
    partial_center = torch.as_tensor(pc_center, device=points.device).float().reshape(3)
    partial_scale = torch.as_tensor(pc_scale, device=points.device).float().reshape(())
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("complete_points_da3 must have shape [N,3]")
    if not bool(torch.isfinite(partial_scale)) or float(partial_scale) <= 0.0:
        raise ValueError("pc_scale must be finite and positive")
    complete_local = (points - partial_center) / partial_scale
    target_center_local = (center - partial_center) / partial_scale
    recentered = complete_local - target_center_local
    finite = torch.isfinite(recentered).all(dim=-1)
    if not bool(finite.any()):
        raise ValueError("complete object has no finite point in the DA3-local frame")
    max_abs = recentered[finite].abs().amax()
    if not bool(torch.isfinite(max_abs)) or float(max_abs) <= 1.0e-8:
        raise ValueError("complete object is degenerate after DA3-local recentering")
    result = torch.log(0.5 / max_abs)
    if not bool(torch.isfinite(result)):
        raise ValueError("complete-object log scale is not finite")
    return result


def _complete_mesh_vertices_world(
    record: dict[str, Any],
    *,
    scene_root: str | Path,
    subset: str,
    coordinate_system: str,
    scene_units: float,
) -> np.ndarray:
    """Flatten a manifest mesh and express it in dataset-Z-up world metres.

    Formal Gen/Real2Sim meshes are composed in a right-handed Y-up semantic
    frame, while masks, cameras and ``bbox_9dof_dataset_z_up`` use dataset
    Z-up.  The left multiplication below is therefore part of the semantic
    alignment, not an optional augmentation.  A dedicated dataset-Z-up pose
    takes precedence and must not receive this conversion a second time.
    """

    model = record.get("model", record)
    value = (
        model.get("path") or model.get("uri")
        if isinstance(model, dict)
        else model
    )
    if not value:
        raise ValueError("foreground object has no complete-mesh path")
    mesh_path = Path(str(value)).expanduser()
    if not mesh_path.is_absolute():
        mesh_path = Path(scene_root).expanduser() / mesh_path
    if not mesh_path.is_file():
        raise FileNotFoundError(f"complete object mesh does not exist: {mesh_path}")
    vertices, _ = load_mesh_arrays(mesh_path)

    dataset_z_up_pose = record.get("world_from_canonical_model_dataset_z_up")
    pose = dataset_z_up_pose
    if pose is None:
        pose = record.get("world_from_model")
    if pose is not None:
        matrix = np.asarray(pose, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("complete-object world pose must be a finite 4x4 matrix")
        if dataset_z_up_pose is None:
            note = str(record.get("pose_note") or "").lower()
            system = str(coordinate_system or record.get("coordinate_system") or "").lower()
            needs_axis_conversion = (
                "composed_glb_right_handed_y_up" in system
                or str(subset).lower() in {"gen", "real2sim"}
                or "y_up" in note
                or "y-up" in note
                or "composed" in note
            )
            if needs_axis_conversion:
                matrix = np.asarray(Y_UP_TO_Z_UP, dtype=np.float64) @ matrix
        vertices = np.asarray(transform_points(vertices, matrix), dtype=np.float64)

    units = float(scene_units)
    if not np.isfinite(units) or units <= 0.0:
        raise ValueError("scene_units must be finite and positive")
    vertices = vertices * units
    finite = np.isfinite(vertices).all(axis=1)
    if not bool(finite.any()):
        raise ValueError("complete object mesh has no finite world-space vertices")
    return vertices[finite]


def build_observation_metadata(
    pc_centers: torch.Tensor,
    pc_scales: torch.Tensor,
    scene_reference_scale: float,
) -> torch.Tensor:
    """Build the four scale-invariant metadata values for every object."""
    if pc_centers.ndim != 2 or pc_centers.shape[-1] != 3:
        raise ValueError("pc_centers must have shape [N,3]")
    if pc_scales.ndim not in (1, 2):
        raise ValueError("pc_scales must have shape [N] or [N,1]")
    scales = pc_scales.reshape(-1)
    if scales.shape[0] != pc_centers.shape[0]:
        raise ValueError("pc_centers and pc_scales must have the same object count")
    reference = float(scene_reference_scale)
    if not np.isfinite(reference) or reference <= 1.0e-5:
        raise ValueError("scene_reference_scale must be finite and positive")
    return torch.cat((pc_centers / reference, (scales / reference).log()[:, None]), dim=-1)


def select_scene_views(
    config: DepthToTranslationConfig,
    scene: dict[str, Any],
    count: int,
    seed: int,
    *,
    use_metric_depth: bool = True,
) -> list[dict[str, Any]]:
    """Select up to count views from one region using the shared policy."""
    from multi_view_trellisv2_common.view_selection import select_scene_views as select_region

    first_rgb = Path(str(next(iter(scene["frames"]))["rgb"]["path"]))
    root = Path(str(scene.get("_dtt_root", first_rgb.parents[2] if first_rgb.is_absolute() else ".")))
    selection = select_region(
        scene, count, seed, source=_FrameSource(root), workers=config.io_workers,
        use_metric_depth=use_metric_depth,
        art_view_analysis_cache_dir=getattr(config, "art_view_analysis_cache_dir", None),
    )
    frames = {int(frame["view_index"]): frame for frame in scene["frames"]}
    return [dict(frames[index]) for index in selection["view_indices"]]


class DepthTranslationDataset:
    """Random complete-scene sampler used by the trainer."""

    def __init__(
        self,
        config: DepthToTranslationConfig,
        *,
        device: torch.device | str | None = None,
        da3: Any | None = None,
        codvae: Any | None = None,
        vecsetx: Any | None = None,
        dino: Any | None = None,
        require_depth: bool = True,
        geometry_provider: Any | None = None,
        scene_index: SceneIndex | None = None,
        process_gen_only: bool = False,
    ):
        self.config = config
        self.geometry_provider = geometry_provider
        self.require_depth = bool(require_depth)
        self._process_gen_only = process_gen_only
        self.index = scene_index if scene_index is not None else SceneIndex.build(
            config.dataset_root,
            config.index_path,
            workers=config.scene_scan_workers,
            subsets=config.subsets,
            require_views=config.min_views,
            require_depth=self.require_depth,
            process_gen_only=process_gen_only,
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.da3 = da3
        self.vecsetx = vecsetx if vecsetx is not None else codvae
        self.codvae = self.vecsetx
        self.dino = dino
        self.selector = None
        self._scene_cache: dict[str, dict[str, Any]] = {}
        self._front3d_sources: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.index.scenes)

    @cached_property
    def _evaluation_index(self) -> SceneIndex:
        test_subsets = {"art", "process"}.intersection(self.config.subsets)
        test = SceneIndex.build(
            self.config.dataset_root,
            workers=self.config.scene_scan_workers,
            subsets=test_subsets,
            require_views=self.config.min_views,
            require_depth=self.require_depth,
            art_split="test",
            process_split="test",
            process_gen_only=self._process_gen_only,
        )
        entries = [entry for entry in self.index.scenes if entry.subset not in test_subsets]
        entries.extend(test.scenes)
        return SceneIndex(self.index.root, tuple(sorted(entries, key=lambda entry: entry.scene_id)))

    def for_evaluation(self) -> "DepthTranslationDataset":
        """Share the frozen models with a sampler over the evaluation scene pool."""
        if not {"art", "process"}.intersection(self.config.subsets):
            return self
        index = self._evaluation_index
        dataset = copy(self)
        dataset.index = index
        dataset._scene_cache = {}
        return dataset

    def __getitem__(self, step: int) -> SceneSample:
        """Dataset-compatible alias; the integer is the global-step seed."""
        return self.sample(int(step))

    def sample_training(
        self, step: int, *, sample_rank: int = 0, _synchronize_cuda: bool = False,
    ) -> SceneSample:
        """Draw the training source once, independently of the view schedule."""
        from multi_view_trellisv2_common.front3d_training import choose_front3d

        if not self.require_depth:
            raise RuntimeError("Training requires GT depth")
        front3d = choose_front3d(
            self.config.front3d_probability, seed=self.config.seed,
            step=int(step), rank=int(sample_rank),
        )
        if front3d:
            from .front3d import Front3DTranslationSource

            if sample_rank not in self._front3d_sources:
                self._front3d_sources[sample_rank] = Front3DTranslationSource(
                    self.config, rank=sample_rank,
                )
            sample = self._front3d_sources[sample_rank].sample(
                self, int(step), synchronize_cuda=_synchronize_cuda,
            )
        else:
            sample = self.sample(
                int(step), sample_rank=sample_rank, build_targets=True,
                _synchronize_cuda=_synchronize_cuda,
            )
        sample.metadata.update(
            data_source="3DFRONT" if front3d else "formal",
            front3d_probability=float(self.config.front3d_probability),
        )
        return sample

    def sample_observation(
        self,
        step: int,
        *,
        scene_id: str | None = None,
        view_indices: Iterable[int] | None = None,
        view_count: int | None = None,
        randomize_view_count: bool = False,
        sample_rank: int = 0,
        apply_boundary_filter: bool = True,
    ) -> SceneSample:
        """Build depth and camera observations for translation inference."""
        return self.sample(
            step,
            scene_id=scene_id,
            view_indices=view_indices,
            view_count=view_count,
            randomize_view_count=randomize_view_count,
            sample_rank=sample_rank,
            build_targets=False,
            apply_boundary_filter=apply_boundary_filter,
        )

    def _load_scene(self, entry: SceneEntry) -> dict[str, Any]:
        return load_indexed_scene(entry, require_depth=self.require_depth, cache=self._scene_cache,
                                  cache_root=Path(self.config.output_dir) / "art_cache",
                                  cache_geometry=self.config.cache_art_scene_geometry)

    def _select_views(
        self,
        scene: dict[str, Any],
        count: int,
        seed: int,
        *,
        use_metric_depth: bool = True,
    ) -> tuple[list[dict[str, Any]], list[int]]:
        selected = select_scene_views(
            self.config,
            scene,
            count,
            seed,
            use_metric_depth=use_metric_depth,
        )
        return selected, [int(frame["view_index"]) for frame in selected]

    def _ensure_models(self) -> None:
        if self.da3 is None and getattr(self, "geometry_provider", None) is None:
            from multi_view_trellisv2_common.da3 import DepthAnything3Runner
            self.da3 = DepthAnything3Runner(
                self.config.da3_checkpoint,
                self.device,
                self.config.precision,
                parameter_dtype=self.config.frozen_precision,
            )
        if self.vecsetx is None:
            # ``codvae`` is retained as a constructor compatibility name, but
            # the depth-to-translation representation is now VecSetX.
            from .vecsetx import LocalVecSetXEncoder
            self.vecsetx = LocalVecSetXEncoder(
                self.config.vecsetx_checkpoint,
                self.device,
                point_count=self.config.vecsetx_point_count,
                parameter_dtype=self.config.frozen_precision,
            )
            self.codvae = self.vecsetx
        if not hasattr(self, "dino") or self.dino is None:
            from .vision import FrozenDINOv3Encoder
            self.dino = FrozenDINOv3Encoder(
                self.config.dinov3_checkpoint,
                self.device,
                parameter_dtype=self.config.frozen_precision,
            )

    @staticmethod
    def _foreground_reference_scale(
        da3_depth: torch.Tensor,
        masks: list[np.ndarray],
        foreground_ids: set[int],
    ) -> float:
        """Return the per-sample DA3 reference depth used by 4D metadata."""
        values: list[torch.Tensor] = []
        for depth, mask_np in zip(da3_depth, masks):
            mask = torch.from_numpy(np.isin(mask_np, tuple(foreground_ids))).to(
                device=depth.device,
                dtype=torch.bool,
            )
            if tuple(mask.shape) != tuple(depth.shape):
                mask = F.interpolate(mask[None, None].float(), size=depth.shape, mode="nearest-exact")[0, 0] > 0.5
            valid = mask & torch.isfinite(depth) & (depth > 1e-5)
            if bool(valid.any()):
                values.append(depth[valid].float())
        if not values:
            for depth in da3_depth:
                valid = torch.isfinite(depth) & (depth > 1e-5)
                if bool(valid.any()):
                    values.append(depth[valid].float())
        if not values:
            raise RuntimeError("DA3 returned no valid depth for scene reference scale")
        reference = float(torch.median(torch.cat(values)))
        if not np.isfinite(reference) or reference <= 1e-5:
            raise RuntimeError(f"Invalid DA3 scene reference scale: {reference}")
        return reference

    @staticmethod
    def _sample_da3_over_gt_scale(
        da3_depth: torch.Tensor,
        truth_depth: list[np.ndarray],
        masks: list[np.ndarray],
        foreground_ids: set[int],
        min_valid_pixels: int,
    ) -> tuple[float | None, int]:
        """Legacy foreground depth-ratio diagnostic."""
        logs: list[torch.Tensor] = []
        valid_count = 0
        for predicted, gt_np, mask_np in zip(da3_depth, truth_depth, masks):
            foreground = np.isin(mask_np, tuple(foreground_ids))
            target_size = tuple(predicted.shape)
            resized_mask = F.interpolate(
                torch.from_numpy(foreground.astype(np.float32))[None, None].to(predicted.device),
                size=target_size,
                mode="nearest",
            )[0, 0] > 0.5
            resized_gt = F.interpolate(
                torch.from_numpy(np.asarray(gt_np, dtype=np.float32))[None, None].to(predicted.device),
                size=target_size,
                mode="nearest",
            )[0, 0]
            valid = (
                resized_mask
                & torch.isfinite(resized_gt)
                & (resized_gt > 1e-5)
                & torch.isfinite(predicted)
                & (predicted > 1e-5)
            )
            if bool(valid.any()):
                values = torch.log(predicted[valid] / resized_gt[valid]).float()
                values = values[torch.isfinite(values)]
                if values.numel():
                    logs.append(values)
                    valid_count += int(values.numel())
        if valid_count < int(min_valid_pixels) or not logs:
            return None, valid_count
        log_values = torch.cat(logs)
        rho = float(torch.exp(torch.median(log_values)))
        if not np.isfinite(rho) or rho <= 0.0:
            return None, valid_count
        return rho, valid_count

    @staticmethod
    def _gt_center_in_da3_first_camera(
        center_first_gt: np.ndarray,
        gt_camera_from_first: np.ndarray,
        gt_intrinsics: np.ndarray,
        da3_cameras_from_first: Any,
        da3_intrinsics: Any,
        da3_over_gt_scale: float,
        visible_views: list[bool] | None = None,
    ) -> np.ndarray | None:
        """Express a GT center in the selected views' DA3 first-camera gauge.

        GT is used only to define the target.  For each visible view, project
        the GT center with GT K, unproject the DA3-scaled depth with DA3 K,
        then apply the inverse predicted DA3 relative camera.  The target and
        the multi-view cloud therefore share the same DA3 camera gauge even
        when DA3's relative pose is biased.
        """
        center_first_gt = np.asarray(center_first_gt, dtype=np.float64).reshape(3)
        gt_camera_from_first = np.asarray(gt_camera_from_first, dtype=np.float64)
        gt_intrinsics = np.asarray(gt_intrinsics, dtype=np.float64)
        da3_cameras = (
            da3_cameras_from_first.detach().cpu().numpy()
            if torch.is_tensor(da3_cameras_from_first)
            else np.asarray(da3_cameras_from_first)
        ).astype(np.float64, copy=False)
        da3_k = (
            da3_intrinsics.detach().cpu().numpy()
            if torch.is_tensor(da3_intrinsics)
            else np.asarray(da3_intrinsics)
        ).astype(np.float64, copy=False)
        if gt_camera_from_first.shape != (len(gt_intrinsics), 4, 4):
            raise ValueError("gt_camera_from_first must have shape [V,4,4]")
        if da3_cameras.shape != gt_camera_from_first.shape or da3_k.shape != (len(gt_intrinsics), 3, 3):
            raise ValueError("DA3 cameras/intrinsics do not match GT view count")
        visible = [True] * len(gt_intrinsics) if visible_views is None else list(visible_views)
        candidates: list[np.ndarray] = []
        for index, is_visible in enumerate(visible):
            if not is_visible:
                continue
            center_view_gt = gt_camera_from_first[index, :3, :3] @ center_first_gt + gt_camera_from_first[index, :3, 3]
            z_gt = float(center_view_gt[2])
            if not np.isfinite(center_view_gt).all() or z_gt <= 1.0e-5:
                continue
            pixel_h = gt_intrinsics[index] @ center_view_gt
            pixel = pixel_h[:2] / max(float(pixel_h[2]), 1.0e-8)
            k = da3_k[index]
            z_da3 = z_gt * float(da3_over_gt_scale)
            center_view_da3 = np.asarray(
                [
                    (pixel[0] - k[0, 2]) * z_da3 / max(float(k[0, 0]), 1.0e-8),
                    (pixel[1] - k[1, 2]) * z_da3 / max(float(k[1, 1]), 1.0e-8),
                    z_da3,
                ],
                dtype=np.float64,
            )
            da3 = da3_cameras[index]
            candidates.append(da3[:3, :3].T @ (center_view_da3 - da3[:3, 3]))
        return np.median(np.stack(candidates, axis=0), axis=0) if candidates else None

    @staticmethod
    def _unproject(depth: torch.Tensor, intrinsic: torch.Tensor, camera_from_first: torch.Tensor, mask: torch.Tensor, max_points: int, seed: int) -> torch.Tensor:
        height, width = depth.shape
        mask = mask.to(device=depth.device, dtype=torch.bool)
        valid = mask & torch.isfinite(depth) & (depth > 1e-5)
        y, x = torch.where(valid)
        if x.numel() == 0:
            return torch.empty((0, 3), dtype=torch.float32)
        if x.numel() > max_points:
            generator = torch.Generator(device=depth.device).manual_seed(seed)
            keep = torch.randperm(x.numel(), generator=generator, device=depth.device)[:max_points]
            x, y = x[keep], y[keep]
        z = depth[y, x]
        fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
        camera = torch.stack(((x.float() - cx) * z / fx.clamp_min(1e-6), (y.float() - cy) * z / fy.clamp_min(1e-6), z), dim=-1)
        rotation = camera_from_first[:3, :3]
        translation = camera_from_first[:3, 3]
        return (rotation.transpose(0, 1) @ (camera - translation).T).T.float()

    @staticmethod
    def _unproject_batch(
        depth: torch.Tensor,
        intrinsic: torch.Tensor,
        camera_from_first: torch.Tensor,
        masks: torch.Tensor,
        max_points: int,
        seed: int,
    ) -> list[torch.Tensor]:
        """Unproject all object masks for one view in batched CUDA kernels.

        The old path launched ``torch.where`` and a tiny matrix multiply once
        per object and view (often hundreds of launches per sample).  That
        launch/synchronization overhead left the GPU mostly idle between
        kernels.  This helper finds valid pixels for every object together,
        caps each object's candidates deterministically, and performs one
        batched camera transform.  Returned tensors remain variable-length so
        the downstream geometry/FPS contract is unchanged.
        """
        if masks.ndim != 3 or tuple(masks.shape[1:]) != tuple(depth.shape):
            raise ValueError("masks must have shape [N,H,W] matching depth")
        objects = int(masks.shape[0])
        if objects == 0:
            return []
        device = depth.device
        valid = masks.to(device=device, dtype=torch.bool)
        valid &= torch.isfinite(depth)[None]
        valid &= depth[None] > 1e-5
        coordinates = torch.nonzero(valid, as_tuple=False)
        if coordinates.numel() == 0:
            return [torch.empty((0, 3), dtype=torch.float32, device=device) for _ in range(objects)]

        # ``counts`` is the only host-visible synchronization here.  Materialize
        # all counts in one transfer before the Python slicing loop; calling
        # ``counts[object_index].item()`` in that loop would synchronize once
        # per object/view and serialize the CUDA stream.
        counts = torch.bincount(coordinates[:, 0], minlength=objects)
        counts_cpu = counts.detach().cpu().tolist()
        selected: list[torch.Tensor] = []
        selected_counts: list[int] = []
        offset = 0
        for object_index in range(objects):
            count = int(counts_cpu[object_index])
            end = offset + count
            object_coordinates = coordinates[offset:end, 1:]
            if count > max_points:
                generator = torch.Generator(device=device).manual_seed(int(seed) + object_index * 101)
                keep = torch.randperm(count, generator=generator, device=device)[:max_points]
                object_coordinates = object_coordinates[keep]
                count = int(max_points)
            selected.append(object_coordinates)
            selected_counts.append(count)
            offset = end

        width = max(selected_counts, default=0)
        if width == 0:
            return [torch.empty((0, 3), dtype=torch.float32, device=device) for _ in range(objects)]
        x = torch.zeros((objects, width), dtype=torch.long, device=device)
        y = torch.zeros_like(x)
        for object_index, object_coordinates in enumerate(selected):
            count = selected_counts[object_index]
            if count:
                y[object_index, :count] = object_coordinates[:, 0]
                x[object_index, :count] = object_coordinates[:, 1]
        z = depth[y, x]
        fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
        camera = torch.stack(
            (
                (x.float() - cx) * z / fx.clamp_min(1e-6),
                (y.float() - cy) * z / fy.clamp_min(1e-6),
                z,
            ),
            dim=-1,
        )
        rotation = camera_from_first[:3, :3]
        translation = camera_from_first[:3, 3]
        transformed = torch.matmul(camera - translation, rotation).float()
        return [transformed[index, :count] for index, count in enumerate(selected_counts)]

    def sample(
        self,
        step: int,
        *,
        scene_id: str | None = None,
        view_indices: Iterable[int] | None = None,
        view_count: int | None = None,
        randomize_view_count: bool = False,
        sample_rank: int = 0,
        build_targets: bool = True,
        apply_boundary_filter: bool = True,
        scene_payload: dict[str, Any] | None = None,
        frame_source: Any = None,
        _resample_attempt: int = 0,
        _synchronize_cuda: bool = False,
    ) -> SceneSample:
        """Build observations, optionally reading paths from a prepared scene manifest."""
        if not self.require_depth:
            raise RuntimeError("DTT observations require GT depth and cameras")
        # Include rank in every sample seed so DDP workers do not repeatedly
        # train on the exact same scene/view selection.
        sample_seed = (
            self.config.seed
            + int(step) * 1000003
            + int(sample_rank) * 9176
            + int(_resample_attempt) * 104729
        )
        rng = random.Random(sample_seed)
        # A staging directory may contain an atomically committed manifest
        # whose exporter later recorded a composition failure.  Validate it
        # at load time and deterministically skip it without shrinking the
        # persistent index for another process.
        scene = None
        entry = None
        last_error: Exception | None = None
        if scene_id is not None:
            requested_entries = [
                candidate for candidate in self.index.scenes
                if candidate.scene_id == str(scene_id)
            ]
            if not requested_entries:
                raise KeyError(f"Scene {scene_id!r} is not present in the dataset index")
        else:
            requested_entries = list(self.index.scenes)
        for _ in range(min(64, len(requested_entries))):
            candidate = (
                requested_entries[0]
                if scene_id is not None
                else requested_entries[rng.randrange(len(requested_entries))]
            )
            try:
                scene = scene_payload if scene_payload is not None else self._load_scene(candidate)
                entry = candidate
                break
            except RuntimeError as exc:
                last_error = exc
                continue
        if scene is None or entry is None:
            raise RuntimeError("No complete formal scene could be sampled") from last_error
        fixed_view_indices = (
            [int(index) for index in view_indices]
            if view_indices is not None
            else None
        )
        if fixed_view_indices is not None:
            if not fixed_view_indices or len(fixed_view_indices) != len(set(fixed_view_indices)):
                raise ValueError("view_indices must be a non-empty unique sequence")
            count = int(view_count or len(fixed_view_indices))
            if count != len(fixed_view_indices):
                raise ValueError("view_count must match the length of view_indices")
            if any(index < 0 or index >= len(scene["frames"]) for index in fixed_view_indices):
                raise IndexError(f"view_indices out of range for scene {entry.scene_id}")
        else:
            count = int(view_count or (rng.choice(self.config.view_buckets) if randomize_view_count else self.config.view_buckets[int(step) % len(self.config.view_buckets)]))
        # Normalize the exporter flag once.  From this point onward, semantic
        # interception matches are indistinguishable from explicit
        # ``is_background=true`` records.
        registry = _normalize_background_registry(scene["objects"])
        # The object registry describes the whole scene, while this training
        # sample is deliberately view-local.  Visibility is computed from the
        # selected instance masks below; an object with no selected-view mask
        # must never reach FPS/VecSetX or the translation loss.
        backgrounds = [item for item in registry if item["is_background"]]
        foreground_all = [item for item in registry if not item["is_background"]]
        foreground_all.sort(key=lambda item: int(item["mask_id"]))
        bg_ids = {int(item["mask_id"]) for item in backgrounds}
        source = frame_source if frame_source is not None else _FrameSource(Path(entry.path))

        def load_bundle(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            rgb = source.load_rgb(frame)
            mask = source.load_instance_id(frame)
            depth = source.load_metric_depth(frame)
            return rgb, mask, depth

        # Shared region selection normally returns useful foreground views. Keep
        # a deterministic retry in case a selector/configuration returns a set
        # whose masks contain no foreground instance at all.
        selected: list[dict[str, Any]] | None = None
        view_indices: list[int] | None = None
        bundles: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] | None = None
        visible_view_counts: dict[int, int] = {}
        for selection_attempt in range(1 if fixed_view_indices is not None else 8):
            if fixed_view_indices is not None:
                candidate_indices = list(fixed_view_indices)
                candidate_selected = [scene["frames"][index] for index in candidate_indices]
            else:
                candidate_selected, candidate_indices = self._select_views(
                    scene,
                    count,
                    self.config.seed
                    + int(step)
                    + int(sample_rank) * 9176
                    + int(_resample_attempt) * 104729
                    + selection_attempt * 1009,
                    use_metric_depth=True,
                )
            if self.config.io_workers > 1 and len(candidate_selected) > 1:
                with ThreadPoolExecutor(max_workers=min(self.config.io_workers, len(candidate_selected)), thread_name_prefix="dtt-view-load") as pool:
                    candidate_bundles = list(pool.map(load_bundle, candidate_selected))
            else:
                candidate_bundles = [load_bundle(frame) for frame in candidate_selected]
            candidate_masks = [bundle[1] for bundle in candidate_bundles]
            if build_targets:
                candidate_depths = [bundle[2] for bundle in candidate_bundles]
                candidate_counts = {
                    int(item["mask_id"]): sum(
                        bool(np.any((mask == int(item["mask_id"])) & np.isfinite(depth) & (depth > 1e-5)))
                        for mask, depth in zip(candidate_masks, candidate_depths)
                        if depth is not None
                    )
                    for item in foreground_all
                }
            else:
                candidate_counts = {
                    int(item["mask_id"]): sum(
                        bool(np.any(mask == int(item["mask_id"])))
                        for mask in candidate_masks
                    )
                    for item in foreground_all
                }
            # A scene with no foreground after the effective background policy
            # is valid in exactly the same way as an explicit background-only
            # scene.  It is sampled once and represented by the merged
            # background record below; foreground-bearing scenes still require
            # at least one visible foreground instance.
            if not foreground_all or any(count_value > 0 for count_value in candidate_counts.values()):
                selected, view_indices, bundles = candidate_selected, candidate_indices, candidate_bundles
                visible_view_counts = candidate_counts
                break
        if selected is None or view_indices is None or bundles is None:
            # A foreground-bearing scene can still produce an all-background
            # view set (e.g. Matterport3D regions with sparse instance
            # coverage).  Deterministically draw another scene for this
            # sample instead of terminating every DDP rank.
            if _resample_attempt < 64:
                return self.sample(
                    step,
                    scene_id=scene_id,
                    view_indices=view_indices,
                    view_count=view_count,
                    randomize_view_count=randomize_view_count,
                    sample_rank=sample_rank,
                    build_targets=build_targets,
                    apply_boundary_filter=apply_boundary_filter,
                    scene_payload=scene_payload,
                    frame_source=frame_source,
                    _resample_attempt=_resample_attempt + 1,
                    _synchronize_cuda=_synchronize_cuda,
                )
            raise EmptyObservationError(
                f"Scene {entry.scene_id} has no foreground instance visible in {count} selected views"
            )

        rgb = [bundle[0] for bundle in bundles]
        masks = [bundle[1] for bundle in bundles]
        truth_depth = [bundle[2] for bundle in bundles]

        # Apply the boundary-only Stage1-style filter to the true instance
        # masks in the selected views.  These instances are not
        # discarded: their pixels are folded into the single background cloud
        # below, exactly like exporter-declared/semantic background records.
        filtered_background_ids = (
            filter_boundary_background_mask_ids(
                masks,
                (int(item["mask_id"]) for item in foreground_all),
            )
            if apply_boundary_filter
            else set()
        )
        if filtered_background_ids:
            bg_ids.update(filtered_background_ids)
            foreground_all = [
                item
                for item in foreground_all
                if int(item["mask_id"]) not in filtered_background_ids
            ]

        rgb_tensor = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float().div_(255.0)
        self._ensure_models()
        provider = getattr(self, "geometry_provider", None)
        if provider is None:
            from multi_view_trellisv2_common.da3_geometry import CalibratedDA3Geometry

            # Reuse the loaded runner with the shared DA3 geometry provider.
            provider = CalibratedDA3Geometry(
                self.config.da3_checkpoint, self.config.precision,
                parameter_dtype=self.config.frozen_precision)
            provider.runner = self.da3
        try:
            da3_depth, da3_cameras, da3_intrinsics, geometry_metadata = provider(
                scene=scene, frames=selected, truth_depth=truth_depth,
                seed=sample_seed, device=self.device, images=rgb_tensor,
            )
        except Exception as exc:
            exc.sample_context = {
                "scene_id": entry.scene_id, "subset": entry.subset,
                "view_indices": list(view_indices),
                "source_view_index": scene.get("source", {}).get("view_index"),
                "source_rgb": scene.get("source", {}).get("rgb"),
            }
            raise
        truth_depth = geometry_metadata["truth_depth"]
        # Keep DA3 geometry on the selected GPU.  Unprojection, FPS and
        # normalisation can then run without a forced GPU->CPU synchronization.
        da3_depth = da3_depth.float()
        da3_cameras = da3_cameras.float()
        da3_intrinsics = da3_intrinsics.float()
        gt_intrinsics = geometry_metadata["gt_intrinsics"]
        # Compute the reference scale from observation depth, like pc_center and pc_scale.
        foreground_ids = {int(item["mask_id"]) for item in foreground_all}
        scene_reference_scale = self._foreground_reference_scale(da3_depth, masks, foreground_ids)
        rho_s = 1.0  # Observations already live in the clean GT first-camera frame.
        rho_valid_pixels = 0
        anchor_from_world = None
        gt_camera_from_first = None
        da3_cameras_target_np = None
        da3_intrinsics_target_np = None
        if build_targets:
            if len(truth_depth) != len(selected) or any(depth is None for depth in truth_depth):
                raise RuntimeError("Training target construction requires GT depth for every selected view")
            rho_valid_pixels = sum(int(np.count_nonzero(
                np.isfinite(d) & (d > 0) & np.isin(m, tuple(foreground_ids))
            )) for d, m in zip(truth_depth, masks))
            anchor_from_world, _, gt_camera_from_first = compile_first_camera_targets(
                selected, str(scene["subset"])
            )
            # Keep the existing target transform and its visibility guards.
            # Equal GT cameras/K and rho=1 make that rebase an identity; do
            # not fit residual prediction errors into the supervision again.
            da3_cameras_target_np = gt_camera_from_first
            da3_intrinsics_target_np = gt_intrinsics
        scene_units = float(scene.get("scene", {}).get("units_in_meters", 1.0) or 1.0)
        if not np.isfinite(scene_units) or scene_units <= 0.0:
            raise RuntimeError(f"Scene {entry.scene_id} has invalid units_in_meters={scene_units}")
        coordinate_system = str(
            scene.get("coordinate_system")
            or scene.get("scene", {}).get("coordinate_system")
            or ""
        )

        # Semantic background interception is intentionally independent of the
        # exporter flag; the stage1 taxonomy is part of this experiment's
        # reproducibility contract.  All background pixels share one cloud.
        foreground = [item for item in foreground_all if visible_view_counts.get(int(item["mask_id"]), 0) > 0]
        background_visible = bool(bg_ids) and any(bool(np.isin(mask, tuple(bg_ids)).any()) for mask in masks)
        records = ([{"mask_id": -1, "object_id": "background", "category": "background", "is_background": True}] if background_visible else []) + foreground
        records = records[: self.config.max_objects]
        visible_views_by_mask_id = {
            int(record["mask_id"]): [
                bool(np.any((mask == int(record["mask_id"])) & np.isfinite(depth) & (depth > 1.0e-5)))
                for mask, depth in zip(masks, truth_depth)
            ]
            for record in records
            if build_targets and not bool(record.get("is_background"))
        }

        # Build one object-mask tensor per selected view and unproject all
        # records in a single batched operation.  The previous nested
        # object/view loop launched a separate CUDA ``where`` and transform
        # for every pair, which was the dominant source of low-utilisation
        # gaps during sample preparation.
        object_view_clouds: list[list[torch.Tensor]] = [[] for _ in records]
        for view_index, (mask_np, depth) in enumerate(zip(masks, da3_depth)):
            mask_tensors: list[torch.Tensor] = []
            for record in records:
                is_bg = bool(record.get("is_background"))
                mask = np.isin(mask_np, tuple(bg_ids)) if is_bg else (mask_np == int(record["mask_id"]))
                mask_t = torch.from_numpy(mask)
                if tuple(depth.shape) != tuple(mask_t.shape):
                    mask_t = F.interpolate(mask_t[None, None].float(), size=depth.shape, mode="nearest-exact")[0, 0] > 0.5
                mask_tensors.append(mask_t)
            masks_tensor = torch.stack(mask_tensors).to(device=depth.device, dtype=torch.bool)
            clouds = self._unproject_batch(
                depth,
                da3_intrinsics[view_index],
                da3_cameras[view_index],
                masks_tensor,
                self.config.point_candidates_per_view,
                self.config.seed + int(step) * 17 + int(sample_rank) * 9176 + view_index,
            )
            for object_index, cloud in enumerate(clouds):
                if cloud.numel():
                    object_view_clouds[object_index].append(cloud)

        def build_geometry(item: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.Tensor, torch.Tensor, bool, bool] | None:
            """Build one object's cloud independently of the other objects."""
            object_index, record = item
            is_bg = bool(record.get("is_background"))
            cloud_parts = object_view_clouds[object_index]
            cloud = torch.cat(cloud_parts, dim=0) if cloud_parts else torch.empty((0, 3), device=da3_depth.device)
            # A mask can be present while DA3 returns no usable depth at those
            # pixels.  Such a record has no geometric evidence and must not be
            # converted into an all-zero padded cloud with a tiny scale.
            if not cloud.numel():
                return None
            raw_point_count = int(cloud.shape[0])
            # Remove isolated DA3/depth pixels before the robust local frame
            # and before FPS.  VecSetX therefore sees anchors sampled from the
            # cleaned cloud rather than allowing a handful of bad points to
            # consume FPS slots or stretch its input geometry.
            cloud = _remove_depth_point_cloud_outliers(cloud)
            if not cloud.numel():
                return None
            filtered_point_count = int(cloud.shape[0])
            normalized_cloud, pc_center, pc_scale = _normalize_points(cloud)
            target_valid = False
            target_scale_valid = False
            target_log_scale = torch.zeros((), device=pc_center.device)
            if is_bg:
                target = torch.zeros(3, device=pc_center.device)
            else:
                bbox = np.asarray(record.get("bbox_9dof_dataset_z_up", []), dtype=np.float64)
                enough_geometry = (
                    filtered_point_count >= int(self.config.min_object_points)
                    and float(pc_scale / max(scene_reference_scale, 1.0e-6))
                    >= float(self.config.min_object_scale_ratio)
                )
                if build_targets and rho_s is not None and enough_geometry and bbox.shape == (9,) and np.isfinite(bbox).all():
                    if anchor_from_world is None:
                        raise RuntimeError("GT target transform was not initialized")
                    center_world = bbox[:3] * scene_units
                    center_first = anchor_from_world[:3, :3] @ center_world + anchor_from_world[:3, 3]
                    if (
                        gt_camera_from_first is None
                        or gt_intrinsics is None
                        or da3_cameras_target_np is None
                        or da3_intrinsics_target_np is None
                    ):
                        raise RuntimeError("GT target camera transform was not initialized")
                    center_da3_np = self._gt_center_in_da3_first_camera(
                        center_first,
                        gt_camera_from_first,
                        gt_intrinsics,
                        da3_cameras_target_np,
                        da3_intrinsics_target_np,
                        float(rho_s),
                        visible_views=visible_views_by_mask_id[int(record["mask_id"])],
                    )
                    if center_da3_np is None or not np.isfinite(center_da3_np).all():
                        record["target_skip_reason"] = "bbox center cannot be transformed to DA3"
                        target = torch.zeros(3, device=pc_center.device)
                    else:
                        center_da3 = torch.as_tensor(
                            center_da3_np,
                            dtype=pc_center.dtype,
                            device=pc_center.device,
                        )
                        target = (center_da3 - pc_center) / pc_scale
                        target_valid = bool(torch.isfinite(target).all())
                        if not target_valid:
                            record["target_skip_reason"] = "nonfinite local bbox center"
                            target = torch.zeros_like(target)
                        # The complete mesh follows exactly the same semantic,
                        # unit, GT-camera, DA3-camera and partial-local path as
                        # the centre target.  In particular, the Y-up -> Z-up
                        # conversion is applied before the scene camera, and
                        # the per-view K/camera rebase is identical to
                        # ``_gt_center_in_da3_first_camera``.
                        if not self.config.disable_scale_supervision:
                            try:
                                vertices_world = _complete_mesh_vertices_world(
                                    record,
                                    scene_root=entry.path,
                                    subset=str(scene.get("subset", entry.subset)),
                                    coordinate_system=coordinate_system,
                                    scene_units=scene_units,
                                )
                                vertices_first = np.asarray(
                                    transform_points(vertices_world, anchor_from_world),
                                    dtype=np.float64,
                                )
                                complete_da3_parts: list[np.ndarray] = []
                                # Bound the temporary [views, vertices, 3] tensor
                                # for large topology-bearing GLBs without changing
                                # the exact per-coordinate median transform.
                                for vertex_start in range(0, len(vertices_first), 65536):
                                    vertex_stop = min(vertex_start + 65536, len(vertices_first))
                                    vertices_da3_np = gt_first_to_da3_first(
                                        vertices_first[vertex_start:vertex_stop],
                                        gt_camera_from_first,
                                        gt_intrinsics,
                                        da3_cameras_target_np,
                                        da3_intrinsics_target_np,
                                        float(rho_s),
                                        visible_views=visible_views_by_mask_id[
                                            int(record["mask_id"])
                                        ],
                                    )
                                    complete_da3_parts.append(
                                        np.asarray(vertices_da3_np, dtype=np.float32)
                                    )
                                complete_da3 = np.concatenate(complete_da3_parts, axis=0)
                                target_log_scale = build_target_log_scale(
                                    torch.from_numpy(complete_da3),
                                    torch.from_numpy(np.asarray(center_da3_np, dtype=np.float32)),
                                    pc_center.detach().cpu(),
                                    pc_scale.detach().cpu(),
                                ).to(device=pc_center.device)
                                target_scale_valid = bool(
                                    target_valid and torch.isfinite(target_log_scale)
                                )
                            except (ImportError, OSError, TypeError, ValueError):
                                # A malformed/missing complete asset cannot define
                                # the scale target.  Retain the object and its
                                # already valid centre supervision, but exclude
                                # the scale quantity from its loss.
                                target_log_scale = torch.zeros((), device=pc_center.device)
                                target_scale_valid = False
                else:
                    target = torch.zeros(3, device=pc_center.device)
            # FPS is applied to all normalized clouds in one batched call
            # below; retaining this compact pre-FPS tuple keeps the expensive
            # quantile/target work parallel across object workers.
            return record, cloud, normalized_cloud, pc_center, pc_scale, raw_point_count, filtered_point_count, target.float(), target_log_scale.float(), target_valid, target_scale_valid

        # The expensive unprojection/FPS work is independent for each object.
        # Limit torch's intra-op pool so geometry workers do not multiply a
        # large CPU thread pool once per DDP rank.
        if len(records) > 1 and self.config.geometry_workers > 1:
            previous_torch_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with ThreadPoolExecutor(max_workers=min(self.config.geometry_workers, len(records)), thread_name_prefix="dtt-geometry") as pool:
                    geometries = list(pool.map(build_geometry, enumerate(records)))
            finally:
                torch.set_num_threads(previous_torch_threads)
        else:
            geometries = [build_geometry(item) for item in enumerate(records)]
        geometries = [geometry for geometry in geometries if geometry is not None]

        # Objects with too little cleaned geometry are background evidence,
        # not independent supervision examples.  Merge their cleaned clouds
        # into the existing background cloud (or create one when the scene had
        # no exporter-declared background), then recompute the background
        # similarity frame from the combined points before FPS.
        point_filtered_background_ids: set[int] = set()
        small_foreground = [
            geometry
            for geometry in geometries
            if not bool(geometry[0].get("is_background"))
            and int(geometry[6]) < int(self.config.min_object_points)
        ]
        if small_foreground:
            point_filtered_background_ids = {
                int(geometry[0]["mask_id"]) for geometry in small_foreground
            }
            existing_background = [
                geometry
                for geometry in geometries
                if bool(geometry[0].get("is_background"))
            ]
            background_parts = [geometry[1] for geometry in existing_background]
            background_raw_count = sum(
                int(geometry[5]) for geometry in existing_background
            )
            background_parts.extend(geometry[1] for geometry in small_foreground)
            background_cloud = torch.cat(background_parts, dim=0)
            background_normalized, background_center, background_scale = _normalize_points(
                background_cloud
            )
            background_record = (
                existing_background[0][0]
                if existing_background
                else {
                    "mask_id": -1,
                    "object_id": "background",
                    "category": "background",
                    "is_background": True,
                }
            )
            background_geometry = (
                background_record,
                background_cloud,
                background_normalized,
                background_center,
                background_scale,
                background_raw_count
                + sum(int(geometry[5]) for geometry in small_foreground),
                int(background_cloud.shape[0]),
                torch.zeros(3, device=background_center.device),
                torch.zeros((), device=background_center.device),
                False,
                False,
            )
            excluded_geometry_ids = {
                id(geometry)
                for geometry in (*existing_background, *small_foreground)
            }
            geometries = [
                background_geometry,
                *[
                    geometry
                    for geometry in geometries
                    if id(geometry) not in excluded_geometry_ids
                ],
            ]
            bg_ids.update(point_filtered_background_ids)
            foreground = [
                item
                for item in foreground
                if int(item["mask_id"]) not in point_filtered_background_ids
            ]
            background_visible = True

        # ``torch_cluster.fps`` can process variable-length point clouds with
        # a batch vector and per-object ratios.  One call is substantially
        # faster than launching FPS independently for every visible object.
        fps_count = max(int(self.config.points_per_object), int(self.config.vecsetx_point_count))
        fps_seeds = [
            self.config.seed + int(step) * 17 + int(sample_rank) * 9176 + object_index
            for object_index in range(len(geometries))
        ]
        # ``torch_cluster.fps`` uses a global CUDA workspace on some builds and
        # is not safe while another stream is executing the training model.
        # The normal synchronous path keeps the old behavior; the optional
        # prefetch path fences only this short section so DA3/DINO still
        # overlap with the long transformer forward/backward.
        if _synchronize_cuda and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if _synchronize_cuda and self.device.type == "cuda":
            # Older torch-cluster builds assume the legacy/default stream in
            # their CUDA extension.  Run this fenced call there; all other
            # sample stages remain on the prefetch stream and can overlap the
            # transformer.
            with torch.cuda.stream(torch.cuda.default_stream(self.device)):
                sampled_clouds = _fps_batch_device(
                    [geometry[2] for geometry in geometries],
                    fps_count,
                    fps_seeds,
                    self.device,
                )
        else:
            sampled_clouds = _fps_batch_device(
                [geometry[2] for geometry in geometries],
                fps_count,
                fps_seeds,
                self.device,
            )
        if _synchronize_cuda and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        processed_geometries = []
        for geometry, sampled_normalized in zip(geometries, sampled_clouds):
            record, cleaned_cloud, normalized_cloud, pc_center, pc_scale, raw_point_count, filtered_point_count, target, target_log_scale, target_valid, target_scale_valid = geometry
            del cleaned_cloud
            del normalized_cloud
            # Keep a raw-space copy for diagnostics/visualisation while the
            # local VecSetX encoder receives the quantile-normalized FPS cloud.
            points = sampled_normalized * pc_scale + pc_center
            normalized = sampled_normalized.clamp(-1.0, 1.0)
            processed_geometries.append(
                (record, points, normalized, pc_center, pc_scale, raw_point_count, filtered_point_count, target, target_log_scale, target_valid, target_scale_valid)
            )
        geometries = processed_geometries

        if not geometries:
            # A selected scene may contain no usable foreground depth even
            # after view selection.  Treat it as an unavailable draw and
            # resample deterministically, matching the all-background path.
            if _resample_attempt < 64:
                return self.sample(
                    step,
                    scene_id=scene_id,
                    view_count=view_count,
                    randomize_view_count=randomize_view_count,
                    sample_rank=sample_rank,
                    build_targets=build_targets,
                    apply_boundary_filter=apply_boundary_filter,
                    scene_payload=scene_payload,
                    _resample_attempt=_resample_attempt + 1,
                    _synchronize_cuda=_synchronize_cuda,
                )
            raise EmptyObservationError(f"Scene {entry.scene_id} has no usable objects after DA3 depth construction")

        # Encode all object clouds in batches.  VecSetX's point queries are
        # themselves the 1024 geometric anchors; retaining their coordinates
        # is essential because token index alone has no geometric meaning.
        latent_batches: list[torch.Tensor] = []
        anchor_batches: list[torch.Tensor] = []
        for start in range(0, len(geometries), self.config.codvae_batch_size):
            normalized_batch = torch.stack([geometry[2] for geometry in geometries[start:start + self.config.codvae_batch_size]])
            with torch.inference_mode():
                latent_batch, anchor_batch = self.vecsetx.encode_with_anchors(normalized_batch.to(self.device))
                latent_batch = latent_batch.float().cpu()
                anchor_batch = anchor_batch.float().cpu()
            latent_batches.append(latent_batch)
            anchor_batches.append(anchor_batch)
        latents = torch.cat(latent_batches, dim=0)
        anchors_normalized = torch.cat(anchor_batches, dim=0)

        # DINO is run once per selected view set. Feature lookup for each
        # object then only performs depth tests and bicubic patch sampling.
        from .vision import aggregate_visible_features, extract_anchor_view_features
        with torch.inference_mode():
            # Resize only the DINO branch; DA3 and geometry keep native RGB/depth.
            dino_inputs = F.interpolate(
                rgb_tensor.to(self.device),
                size=(int(self.config.image_size), int(self.config.image_size)),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            dino_parts = [
                self.dino(dino_inputs[start:start + int(self.config.dino_batch_size)])
                for start in range(0, dino_inputs.shape[0], int(self.config.dino_batch_size))
            ]
            dino_patch_maps = torch.cat(dino_parts, dim=0)

        # Project and sample all object anchors in bounded batches.  The
        # previous object-at-a-time loop launched a complete projection,
        # occlusion test and bicubic grid_sample for every object.  The
        # batched helper preserves the per-object output order while reducing
        # launch overhead; the chunk size bounds the temporary
        # [objects, views, anchors, feature] tensor.
        feature_storage_dtype = (
            torch.float16
            if self.config.frozen_precision in {"bf16", "fp16"}
            else torch.float32
        )
        rgb_device = rgb_tensor.to(self.device)
        da3_depth_device = da3_depth.to(self.device)
        da3_cameras_device = da3_cameras.to(self.device)
        da3_intrinsics_device = da3_intrinsics.to(self.device)
        objects: list[ObjectGeometry] = []
        feature_chunk_size = max(1, int(self.config.anchor_feature_chunk_size))
        for start in range(0, len(geometries), feature_chunk_size):
            stop = min(start + feature_chunk_size, len(geometries))
            geometry_chunk = geometries[start:stop]
            latent_chunk = latents[start:stop]
            anchors_chunk = anchors_normalized[start:stop]
            # VecSetX queries are in the normalized local object frame. First
            # undo that similarity frame, then transform with DA3's
            # first-camera -> view extrinsics. Do not use the inverse here.
            anchors_first = torch.stack(
                [
                    anchors_object * geometry[4].cpu() + geometry[3].cpu()
                    for geometry, anchors_object in zip(geometry_chunk, anchors_chunk)
                ],
                dim=0,
            ).to(self.device)
            with torch.inference_mode():
                view_features, visible, anchors_camera, _ = extract_anchor_view_features(
                    self.dino,
                    rgb_device,
                    da3_depth_device,
                    da3_cameras_device,
                    da3_intrinsics_device,
                    anchors_first,
                    occlusion_tolerance=float(self.config.occlusion_tolerance),
                    patch_maps=dino_patch_maps,
                    integer_pixel_centres=True,
                )
                # Keep the exact mean/variance equations, but reduce while
                # features are still on the GPU.  Only the compact summaries
                # (and optional diagnostic per-view tensor) cross PCIe.
                visual_mean, visual_variance, _ = aggregate_visible_features(
                    view_features,
                    visible,
                )

            # Transfer each compact chunk once instead of synchronizing once
            # per object.  The optional diagnostic tensor is the only large
            # transfer and is disabled by the production configuration.
            visual_mean_cpu = visual_mean.to(dtype=feature_storage_dtype).cpu()
            visual_variance_cpu = visual_variance.to(dtype=feature_storage_dtype).cpu()
            visible_cpu = visible.cpu()
            anchors_first_cpu = anchors_first.cpu()
            anchors_camera_cpu = anchors_camera.cpu()
            view_features_cpu = (
                view_features.half().cpu()
                if self.config.store_anchor_view_features
                else None
            )

            for local_index, (geometry, latent) in enumerate(
                zip(geometry_chunk, latent_chunk)
            ):
                record, points, normalized, pc_center, pc_scale, raw_point_count, filtered_point_count, target, target_log_scale, target_valid, target_scale_valid = geometry
                is_bg = bool(record.get("is_background"))
                anchors_first_object = anchors_first_cpu[local_index]
                anchors_camera_object = anchors_camera_cpu[local_index]
                visible_object = visible_cpu[local_index]
                mean_object = visual_mean_cpu[local_index]
                variance_object = visual_variance_cpu[local_index]
                # Keep the SceneSample CPU-resident for evaluation/serialization;
                # all expensive GPU work above is complete before this transfer.
                objects.append(ObjectGeometry(
                    int(record["mask_id"]), str(record.get("object_id", "background")), record.get("category"), is_bg,
                    points.cpu(), normalized.cpu(), pc_center.cpu(), pc_scale.cpu(), raw_point_count, target.cpu(), target_log_scale.reshape(1).cpu(), bool(target_valid), bool(target_scale_valid), latent,
                    anchors_first_object.cpu(),
                    anchors_camera_object.cpu(),
                    mean_object,
                    variance_object,
                    visible_object.transpose(0, 1),
                    view_features_cpu[local_index]
                    if view_features_cpu is not None
                    else torch.empty(
                        (view_features.shape[1], 0, view_features.shape[-1]),
                        dtype=torch.float16,
                    ),
                    filtered_point_count=int(filtered_point_count),
                ))

        if not objects:
            raise RuntimeError(f"Scene {entry.scene_id} has no usable objects")
        tokens = []
        valid = []
        scale_valid = []
        observation_metadata = build_observation_metadata(
            torch.stack([o.pc_center for o in objects]),
            torch.stack([o.pc_scale for o in objects]),
            scene_reference_scale,
        )
        for obj in objects:
            if obj.tokens.shape != (1024, 32):
                raise RuntimeError(f"VecSetX object tokens have unexpected shape {tuple(obj.tokens.shape)}")
            # Preserve the one-to-one VecSetX vector/anchor correspondence in
            # the transformer stream; no geometry token is pooled away.
            tokens.append(torch.cat((torch.zeros((3, 32)), obj.tokens, torch.zeros((64, 32))), dim=0))
            valid.append(not obj.is_background and obj.target_valid)
            scale_valid.append(not obj.is_background and obj.target_scale_valid)
        sample_metadata: dict[str, Any] = {
            "target_skip_reasons": {
                str(record["mask_id"]): record["target_skip_reason"]
                for record in registry if record.get("target_skip_reason")
            },
            "skip_reason": (
                "no_valid_foreground_targets" if build_targets and not any(valid) and not any(scale_valid)
                else None
            ),
            "scene_reference_scale_da3": scene_reference_scale,
            "scene_units_in_meters": scene_units,
            "position_units": "scene_meters_after_units_meters",
            "target_units": "clean_GT_first_camera_local_normalized",
            "target_center_contract": "clean world -> clean GT first camera; rho_s=1",
            "target_log_scale_contract": "clean mesh in the observed partial local frame",
            "observation_metadata": "[pc_center_da3/R_scene, log(pc_scale_da3/R_scene)]",
            "anchor_coordinate_contract": "anchors are VecSetX normalized queries; anchor_points_first = anchor*pc_scale+pc_center; anchor_points_camera = R_view_from_first@anchor_points_first+t_view_from_first",
            "visual_feature_contract": "DINOv3 patch features are depth-occlusion filtered and bicubic sampled; mean/variance and per-view features are retained",
            "vggt_scale_used": False,
            "visible_foreground_mask_ids": [int(item["mask_id"]) for item in foreground],
            "visible_foreground_view_counts": {
                str(mask_id): int(view_count)
                for mask_id, view_count in visible_view_counts.items()
                if (
                    view_count > 0
                    and mask_id in foreground_ids
                    and mask_id not in point_filtered_background_ids
                )
            },
            "background_visible": background_visible,
            "background_mask_ids": sorted(int(mask_id) for mask_id in bg_ids),
            "filtered_background_mask_ids": sorted(int(mask_id) for mask_id in filtered_background_ids),
            "point_filtered_background_mask_ids": sorted(
                int(mask_id) for mask_id in point_filtered_background_ids
            ),
            "rgb": rgb_tensor,
            # Evaluation uses the original instance raster to create one
            # per-object view directory with a true-mask overlay.  Keep this
            # compact CPU copy in the sample metadata rather than rereading
            # the scene after inference.
            "selected_masks": np.stack(masks, axis=0),
            "da3_depth": da3_depth.detach().cpu(),
            "da3_camera_from_first": da3_cameras.detach().cpu(),
            "da3_intrinsics": da3_intrinsics.detach().cpu(),
            "build_targets": bool(build_targets),
            "rho_s": rho_s,
        }
        if build_targets:
            sample_metadata.update(
                {
                    "rho_valid_pixels": int(rho_valid_pixels),
                    "truth_depth": truth_depth,
                }
            )
        sample_metadata.update(geometry_metadata)
        return SceneSample(
            entry.scene_id, entry.subset, tuple(view_indices),
            torch.tensor([o.mask_id for o in objects], dtype=torch.long),
            torch.tensor([o.is_background for o in objects], dtype=torch.bool),
            torch.stack(tokens),
            torch.stack([o.target_center_local for o in objects]),
            torch.stack([o.target_log_scale for o in objects]),
            torch.tensor(valid, dtype=torch.bool),
            torch.tensor(scale_valid, dtype=torch.bool),
            torch.stack([o.pc_center for o in objects]),
            torch.stack([o.pc_scale.log() for o in objects]),
            observation_metadata,
            torch.stack([o.tokens for o in objects]),
            torch.stack([o.anchor_points_first for o in objects]),
            torch.stack([o.anchor_points_camera for o in objects]),
            torch.stack([o.anchor_visual_mean for o in objects]),
            torch.stack([o.anchor_visual_variance for o in objects]),
            torch.stack([o.anchor_visible for o in objects]),
            torch.stack([o.anchor_visual_views for o in objects]),
            objects,
            sample_metadata,
        )


__all__ = [
    "SceneEntry",
    "SceneIndex",
    "ObjectGeometry",
    "SceneSample",
    "DepthTranslationDataset",
    "build_observation_metadata",
    "build_target_log_scale",
    "filter_boundary_background_mask_ids",
    "select_scene_views",
    "transform_anchor_points_to_cameras",
]
