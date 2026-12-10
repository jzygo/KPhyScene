"""Scene preparation for the partial-geometry TRELLIS.2 stage-1 run.

View selection, background filtering, VecSetX and DINO features use the shared
DTT pipeline. Geometry comes from noisy GT or DA3 depth
with GT OpenCV cameras. Legacy ``*_da3`` field names remain for callers.

All geometry lives in the clean first camera frame. The observed cloud alone
is perturbed. Targets use ``p_first = p_world @ R_first_world.T + t_first_world``
and ``p_local = (p_first - predicted_center) / partial_scale``, without a noisy
camera warp or an estimated depth ratio. Export inverts this same transform.

"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from multi_view_trellisv2_common.depth_geometry import (
    filter_partial_cloud_contradictions,
)
from multi_view_trellisv2_common.geometry_contract import (
    CLEAN_GT_GEOMETRY_SOURCES,
    GEOMETRY_REBASE_CONTRACT,
    geometry_view_index,
)
from multi_view_trellisv2_common.raster_geometry import resize_intrinsics
from multi_view_trellisv2_common.scene_index import merge_staged_subsets
from multi_view_trellisv2_common.scene_io import (
    load_dataset_scene as _load_scene,
    scene_entry as _scene_entry,
)

from .center_predictor import V2CenterPredictor, load_v2_center_predictor
from .config import ExperimentConfig
from .conditioning import crop_object_views, depth_known_free, image_geometry_states
from .geometry import (
    align_full_to_partial_frame,
    mesh_points_world,
    normalize_partial_by_predicted_center,
    world_points_to_da3_first,
)


# DTT uses the same bound for recoverable scene/view draws.  Keep the retry
# finite: a corrupt index should eventually fail with useful context rather
# than leave one DDP rank spinning forever.
MAX_SAMPLE_ATTEMPTS = 64


@dataclass
class PreparedObject:
    """One foreground object in the new predicted-centre local frame."""

    object_id: str
    mask_id: int
    category: str | None
    mesh_path: str
    partial_da3: torch.Tensor
    partial_local: torch.Tensor
    full_world: torch.Tensor
    full_da3: torch.Tensor
    full_local: torch.Tensor
    predicted_center_da3: torch.Tensor
    true_center_da3: torch.Tensor | None
    partial_scale: torch.Tensor
    rho_s: float
    # One entry per selected view.  Each tensor is [P,3], [P,D], and [P].
    dino_points_by_view: list[torch.Tensor] = field(default_factory=list)
    dino_features_by_view: list[torch.Tensor] = field(default_factory=list)
    dino_visible_by_view: list[torch.Tensor] = field(default_factory=list)
    image_tokens_by_view: list[torch.Tensor] = field(default_factory=list)
    camera_tokens_by_view: list[dict[str, torch.Tensor]] = field(default_factory=list)
    target_valid: bool = False
    record: dict[str, Any] = field(default_factory=dict, repr=False)
    # Sampled full_* clouds remain available for visualisation; supervision
    # uses complete triangles, so mesh_points no longer limits target coverage.
    full_voxel_coords: torch.Tensor | None = None
    full_voxel_resolution: int = 64
    full_voxel_bound: float = 0.5
    # Full-scene depth evidence in the same voxel cube as partial occupancy.
    known_free: torch.Tensor | None = None

    @property
    def merged_local(self) -> torch.Tensor:
        """Return partial and full points with a final column identifying them."""

        partial = torch.cat(
            (self.partial_local, torch.zeros((len(self.partial_local), 1), dtype=self.partial_local.dtype, device=self.partial_local.device)),
            dim=1,
        )
        full = torch.cat(
            (self.full_local, torch.ones((len(self.full_local), 1), dtype=self.full_local.dtype, device=self.full_local.device)),
            dim=1,
        )
        return torch.cat((partial, full), dim=0)


@dataclass
class Stage1SceneSample:
    """Prepared scene and the original DTT sample used to construct it."""

    scene_id: str
    subset: str
    view_indices: tuple[int, ...]
    objects: list[PreparedObject]
    dtt_sample: Any
    scene: dict[str, Any]
    frames: list[dict[str, Any]]
    first_from_world: np.ndarray
    world_from_first: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_numpy_matrix(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"expected finite matrix with shape {shape}, got {matrix.shape}")
    return matrix


def _frame_lookup(scene: Mapping[str, Any], indices: Sequence[int]) -> list[dict[str, Any]]:
    frames = {int(frame["view_index"]): frame for frame in scene.get("frames", ())}
    missing = [int(index) for index in indices if int(index) not in frames]
    if missing:
        raise KeyError(f"scene is missing selected view indices: {missing}")
    return [dict(frames[int(index)]) for index in indices]


def _dtt_config(config: ExperimentConfig):
    """Translate the new compact config to the established DTT config."""

    from depth_to_translation.config import DepthToTranslationConfig

    paths, data, train = config.paths, config.data, config.train
    # Construct defaults first so future DTT fields receive their documented
    # values; assigning known fields keeps this bridge compatible with both
    # the v2 checkout and older ``new_idea`` snapshots.
    dtt = DepthToTranslationConfig()
    dtt.dataset_root = str(Path(paths.staging_root).expanduser())
    dtt.output_dir = str(Path(paths.output_dir).expanduser() / "dtt_cache")
    dtt.art_view_analysis_cache_dir = getattr(paths, "art_view_analysis_cache_dir", None)
    dtt.cache_art_scene_geometry = bool(getattr(data, "cache_art_scene_geometry", False))
    dtt.index_path = (
        str(Path(data.scene_index).expanduser())
        if data.scene_index
        else str(Path(dtt.output_dir) / "scene_index.json")
    )
    dtt.subsets = tuple(merge_staged_subsets(data.subsets))
    dtt.view_buckets = tuple(int(v) for v in data.view_buckets)
    dtt.image_size = int(data.image_size)
    dtt.max_objects = int(data.max_objects)
    # Keep the frozen v2 predictor's training distribution: it saw 8192-point
    # object clouds before VecSetX, while each view contributed at most 4096
    # depth candidates.
    dtt.points_per_object = 8192
    dtt.point_candidates_per_view = int(data.points_per_view)
    dtt.vecsetx_point_count = 8192
    dtt.seed = int(train.seed)
    dtt.da3_checkpoint = str(getattr(paths, "da3_checkpoint", getattr(dtt, "da3_checkpoint", "")))
    dtt.vecsetx_checkpoint = str(getattr(paths, "vecsetx_checkpoint", getattr(dtt, "vecsetx_checkpoint", "")))
    dtt.dinov3_checkpoint = str(paths.dino_checkpoint)
    # Per-view features are required by the new trilinear grid aggregator.
    dtt.store_anchor_view_features = True
    dtt.geometry_workers = max(1, int(data.workers))
    dtt.io_workers = max(1, min(8, int(data.workers)))
    dtt.scene_scan_workers = max(1, min(16, int(data.workers) * 2))
    # New stage-1 intentionally keeps objects with modest visibility; the
    # final local-frame code still drops empty clouds.
    # These are part of the v2 checkpoint's data contract.  Keep them at the
    # original values; ``data.min_points`` only controls the final local-frame
    # guard after DTT has performed its background merge.
    dtt.min_object_points = 1024
    dtt.min_object_scale_ratio = 1.0e-3
    dtt.min_rho_pixels = 32
    dtt.precision = str(train.precision)
    dtt.frozen_precision = str(train.precision)
    return dtt


def _feature_layout(
    features: torch.Tensor | None,
    visible: torch.Tensor | None,
    mean: torch.Tensor | None,
    *,
    anchors: int,
    feature_dim: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Normalise DTT's object feature tensors to view-major lists."""

    if features is None or not torch.is_tensor(features) or features.numel() == 0:
        # Summary-only fallback is useful for old cached DTT samples.  It is a
        # single pseudo-view; training with fresh samples always takes the
        # per-view path above.
        if mean is None or not torch.is_tensor(mean):
            return [], [], []
        f = mean.float().reshape(anchors, -1)
        if f.shape[-1] != feature_dim:
            f = torch.nn.functional.pad(f, (0, max(0, feature_dim - f.shape[-1])))[:, :feature_dim]
        return [torch.zeros((anchors, 3), dtype=torch.float32)], [f], [torch.ones(anchors, dtype=torch.bool)]

    value = features
    if value.ndim == 2:
        value = value[:, None, :]
    if value.ndim != 3:
        raise ValueError(f"per-view features must be [A,V,D] or [V,A,D], got {tuple(value.shape)}")
    # DTT's ObjectGeometry stores [A,V,D].  Accept [V,A,D] as well for old
    # diagnostic files by comparing the known anchor dimension.
    if value.shape[0] == anchors:
        value_avd = value
    elif value.shape[1] == anchors:
        value_avd = value.transpose(0, 1)
    else:
        raise ValueError(f"feature anchor dimension does not match {anchors}: {tuple(value.shape)}")
    view_count = int(value_avd.shape[1])
    feature_views = [value_avd[:, index].float() for index in range(view_count)]

    if visible is None or not torch.is_tensor(visible) or visible.numel() == 0:
        visible_av = torch.ones((view_count, anchors), dtype=torch.bool)
    else:
        visible_value = visible.bool()
        if visible_value.ndim == 1:
            visible_value = visible_value[None]
        if visible_value.ndim != 2:
            raise ValueError(f"visible features must be [V,A] or [A,V], got {tuple(visible_value.shape)}")
        if tuple(visible_value.shape) == (view_count, anchors):
            visible_av = visible_value
        elif tuple(visible_value.shape) == (anchors, view_count):
            visible_av = visible_value.transpose(0, 1)
        else:
            raise ValueError(f"visible shape {tuple(visible_value.shape)} does not match ({view_count},{anchors})")
    points = [torch.zeros((anchors, 3), dtype=torch.float32) for _ in range(view_count)]
    return points, feature_views, [visible_av[index] for index in range(view_count)]


class Stage1Dataset:
    """Build source/target clouds and local DINO evidence on demand.

    ``DepthTranslationDataset`` is instantiated lazily because loading
    VecSetX and DINOv3 can consume several GB.  A caller can inject a small
    DTT-compatible object for unit tests.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        device: torch.device | str | None = None,
        dtt_dataset: Any | None = None,
        center_predictor: V2CenterPredictor | None = None,
        rank: int = 0,
    ) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rank = int(rank)
        self._dtt_config = None
        self._dtt_dataset = dtt_dataset
        self._center_predictor = center_predictor
        self._front3d_source = None

    @property
    def dtt_dataset(self):
        if self._dtt_dataset is None:
            from depth_to_translation.data import DepthTranslationDataset

            self._dtt_config = _dtt_config(self.config)
            self._dtt_dataset = DepthTranslationDataset(
                self._dtt_config,
                device=self.device,
                require_depth=True,
                geometry_provider=self._make_geometry_provider(),
            )
        return self._dtt_dataset

    def _make_geometry_provider(self):
        if getattr(self.config.data, "depth_source", "gt") == "da3":
            from multi_view_trellisv2_common.da3_geometry import CalibratedDA3Geometry

            return CalibratedDA3Geometry(
                self.config.paths.da3_checkpoint,
                self.config.train.precision,
                # Stage3 also inherits this provider with an older data schema.
                head_chunk_size=int(getattr(self.config.data, "da3_head_chunk_size", 2)),
            )
        from multi_view_trellisv2_common.gt_geometry import NoisyGTGeometry

        return NoisyGTGeometry(self.config.data)

    @property
    def center_predictor(self) -> V2CenterPredictor:
        if self._center_predictor is None:
            self._center_predictor = load_v2_center_predictor(
                self.config.paths.dtt_checkpoint,
                device=self.device,
            )
        return self._center_predictor

    def __len__(self) -> int:
        return len(self.dtt_dataset)

    def _predict_centers(self, sample: Any) -> torch.Tensor:
        return self.center_predictor.predict(sample)

    def _mesh_record(self, scene: Mapping[str, Any], mask_id: int) -> dict[str, Any] | None:
        for record in scene.get("objects", ()):
            if int(record.get("mask_id", -999999)) == int(mask_id):
                return dict(record)
        return None

    def _prepare_object(
        self,
        dtt_object: Any,
        record: Mapping[str, Any],
        *,
        predicted_local: torch.Tensor,
        sample: Any,
        first_from_world: np.ndarray,
        world_from_first: np.ndarray,
        scene_units: float,
        rho_s: float,
        scene_payload: Mapping[str, Any],
        gt_cameras: Any | None,
        gt_intrinsics: Any | None,
        da3_cameras: Any | None,
        da3_intrinsics: Any | None,
        prepare_spatial_evidence: bool = True,
        condition_view_indices: Sequence[int] | None = None,
    ) -> PreparedObject | None:
        # Stage3 needs the same validity checks and mesh frame, but no spatial labels.
        partial_da3 = torch.as_tensor(dtt_object.points_raw, dtype=torch.float32).detach().cpu()
        if partial_da3.ndim != 2 or partial_da3.shape[-1] != 3 or partial_da3.shape[0] < int(self.config.data.min_points):
            return None
        sample_metadata = getattr(sample, "metadata", None) or {}
        partial_da3 = filter_partial_cloud_contradictions(
            partial_da3,
            sample_metadata.get("da3_depth"),
            sample_metadata.get("selected_masks"),
            sample_metadata.get("da3_camera_from_first"),
            sample_metadata.get("da3_intrinsics"),
            mask_id=int(record.get("mask_id", getattr(dtt_object, "mask_id", -1))),
            min_points=int(self.config.data.min_points),
        )
        pc_center = torch.as_tensor(dtt_object.pc_center, dtype=torch.float32).reshape(3)
        pc_scale = torch.as_tensor(dtt_object.pc_scale, dtype=torch.float32).reshape(()).clamp_min(1e-6)
        predicted_center = pc_center + pc_scale * torch.as_tensor(predicted_local, dtype=torch.float32).reshape(3).cpu()
        partial_local, partial_scale = normalize_partial_by_predicted_center(
            partial_da3,
            predicted_center,
            bound=float(self.config.data.local_partial_bound),
        )

        model = record.get("model") or {}
        mesh_path = (
            str(model.get("path") or "")
            if isinstance(model, Mapping)
            else str(model)
        )
        if not mesh_path:
            return None
        full_world = mesh_points_world(
            # Pass the complete record so an explicit
            # world_from_canonical_model_dataset_z_up pose takes precedence
            # over the composed-Y-up world_from_model field.
            record,
            point_count=int(self.config.data.mesh_points),
            scene_units=scene_units,
            pose_note=str(record.get("pose_note") or ""),
            subset=str(scene_payload.get("subset") or getattr(sample, "subset", "gen")),
            coordinate_system=str(
                scene_payload.get("coordinate_system")
                or (scene_payload.get("scene", {}) or {}).get("coordinate_system")
                or ""
            ),
            scene_root=scene_payload.get("_dtt_root"),
        )
        full_world = torch.as_tensor(full_world, dtype=torch.float32)
        # Select one affine GT/DA3 rebase for both supervision and export.
        # A median across camera warps is not inverted by any single view,
        # and can also bend triangles relative to their sampled surface.
        visible_views = None
        selected_masks = sample.metadata.get("selected_masks")
        if selected_masks is not None:
            visible_views = [bool(np.any(np.asarray(mask) == int(record.get("mask_id", -1)))) for mask in np.asarray(selected_masks)]
        geometry_view = geometry_view_index(selected_masks, int(record["mask_id"]))
        full_da3 = world_points_to_da3_first(
            full_world,
            first_from_world,
            float(rho_s),
            scene_units=1.0,
            gt_camera_from_first=gt_cameras,
            gt_intrinsics=gt_intrinsics,
            da3_camera_from_first=da3_cameras,
            da3_intrinsics=da3_intrinsics,
            visible_views=visible_views,
            view_index=geometry_view,
        )
        full_da3 = torch.as_tensor(full_da3, dtype=torch.float32)
        full_local = align_full_to_partial_frame(
            full_da3,
            predicted_center,
            partial_scale,
            clip_bound=float(self.config.data.local_clip_bound),
        )
        # A badly mis-centred prediction can place the entire true mesh
        # outside the supervision cube.  There is no useful full latent in
        # that case, so leave the object out of this draw instead of training
        # on an all-zero target.
        if full_local.ndim != 2 or full_local.shape[0] < int(self.config.data.min_points):
            return None

        # DTT's legacy centre target uses a median across views. Do not
        # present that differently warped target as the GT geometry centre.
        bbox = np.asarray(record.get("bbox_9dof_dataset_z_up", []), dtype=np.float32)
        target_valid = bool(getattr(dtt_object, "target_valid", False))
        bbox_valid = bbox.shape == (9,) and bool(np.isfinite(bbox).all())
        center_world = (bbox[:3] * scene_units if bbox_valid else
                        (full_world.amin(dim=0) + full_world.amax(dim=0)).numpy() * 0.5)
        true_center = torch.as_tensor(world_points_to_da3_first(
            np.asarray(center_world).reshape(1, 3), first_from_world, float(rho_s),
            gt_camera_from_first=gt_cameras, gt_intrinsics=gt_intrinsics,
            da3_camera_from_first=da3_cameras, da3_intrinsics=da3_intrinsics,
            visible_views=visible_views, view_index=geometry_view,
        )[0], dtype=torch.float32)

        anchors = torch.as_tensor(getattr(dtt_object, "anchor_points_first", partial_da3), dtype=torch.float32).cpu()
        anchor_local = (anchors - predicted_center[None]) / partial_scale
        raw_features = getattr(dtt_object, "anchor_visual_views", None)
        raw_visible = getattr(dtt_object, "anchor_visible", None)
        raw_mean = getattr(dtt_object, "anchor_visual_mean", None)
        points_by_view, features_by_view, visible_by_view = _feature_layout(
            raw_features,
            raw_visible,
            raw_mean,
            anchors=int(anchor_local.shape[0]),
            feature_dim=int(self.config.model.dino_feature_dim),
        )
        # Every DTT anchor is in the first-camera frame.  Attach the same
        # transformed coordinates to each view; the visibility mask carries
        # the per-view occlusion information.
        points_by_view = [anchor_local.clone() for _ in features_by_view]
        for index in range(len(points_by_view)):
            inside = torch.isfinite(points_by_view[index]).all(dim=-1) & (points_by_view[index].abs() <= float(self.config.data.local_clip_bound)).all(dim=-1)
            visible_by_view[index] = visible_by_view[index].bool() & inside
        if not points_by_view or not any(bool(mask.any()) for mask in visible_by_view):
            return None

        image_tokens_by_view: list[torch.Tensor] = []
        camera_tokens_by_view: list[dict[str, torch.Tensor]] = []
        selected_masks = sample.metadata.get("selected_masks")
        if selected_masks is not None:
            visible_view_indices = [
                view_index
                for view_index, mask_value in enumerate(np.asarray(selected_masks))
                if np.any(np.asarray(mask_value) == int(record.get("mask_id", -1)))
                and (condition_view_indices is None or view_index in condition_view_indices)
            ]
            cameras = sample.metadata.get("da3_camera_from_first")
            intrinsics = sample.metadata.get("da3_intrinsics")
            camera_values = torch.as_tensor(cameras).detach().cpu().float() if cameras is not None else None
            intrinsic_values = torch.as_tensor(intrinsics).detach().cpu().float() if intrinsics is not None else None
            rgb_values = sample.metadata.get("rgb")
            rgb_values = (
                torch.as_tensor(rgb_values).detach().cpu().float()
                if rgb_values is not None
                else None
            )
            if (
                camera_values is not None
                and intrinsic_values is not None
                and rgb_values is not None
                and len(camera_values) == len(selected_masks)
                and len(intrinsic_values) == len(selected_masks)
                and len(rgb_values) == len(selected_masks)
                and visible_view_indices
            ):
                visible_masks = [
                    torch.from_numpy((np.asarray(selected_masks[index]) == int(record.get("mask_id", -1))).astype(np.uint8))
                    for index in visible_view_indices
                ]
                visible_rgb = rgb_values[visible_view_indices]
                visible_intrinsics = intrinsic_values[visible_view_indices].clone()
                integer_pixel_centres = sample.metadata.get("geometry_source") in CLEAN_GT_GEOMETRY_SOURCES
                # DA3 intrinsics are expressed in its depth raster.  Rebase
                # them to the RGB/mask raster before the object crop whenever
                # those resolutions differ.
                depth_value = sample.metadata.get("da3_depth")
                if depth_value is not None:
                    depth_height, depth_width = torch.as_tensor(depth_value).shape[-2:]
                    image_height, image_width = visible_rgb.shape[-2:]
                    visible_intrinsics = resize_intrinsics(
                        visible_intrinsics, (depth_height, depth_width),
                        (image_height, image_width), integer_pixel_centres=integer_pixel_centres)
                states = None
                if prepare_spatial_evidence:
                    states = image_geometry_states(
                        torch.as_tensor(depth_value)[visible_view_indices], visible_masks,
                        camera_values[visible_view_indices], visible_intrinsics,
                        predicted_center, partial_scale,
                        image_size=tuple(visible_rgb.shape[-2:]),
                        bound=float(self.config.data.local_clip_bound),
                        margin=float(self.config.data.free_space_margin),
                        integer_pixel_centres=integer_pixel_centres,
                    )
                crops = crop_object_views(
                    visible_rgb,
                    visible_masks,
                    visible_intrinsics,
                    output_size=int(self.config.data.image_size),
                    integer_pixel_centres=integer_pixel_centres,
                    states=states,
                    include_states=prepare_spatial_evidence,
                )
                # Crucially, encode the cropped RGB itself.  Interpolating the
                # full-image patch map would not reproduce DINO attention on
                # the centered object crop.
                with torch.inference_mode():
                    cropped_maps, prefix_tokens = self.dtt_dataset.dino.trellis_tokens(
                        crops.images.to(self.device)
                    )
                visual_storage_dtype = {
                    "bf16": torch.bfloat16,
                    "fp16": torch.float16,
                }.get(str(self.config.train.precision).lower(), torch.float32)
                cropped_maps = cropped_maps.to(dtype=visual_storage_dtype).cpu()
                prefix_tokens = prefix_tokens.to(dtype=visual_storage_dtype).cpu()
                for local_index, crop_index in enumerate(crops.view_indices.tolist()):
                    view_index = visible_view_indices[int(crop_index)]
                    relative_camera = torch.as_tensor(
                        camera_values[view_index], dtype=torch.float32
                    )
                    image_tokens_by_view.append(cropped_maps[local_index])
                    camera_tokens_by_view.append({
                        "intrinsic": crops.intrinsics[local_index].cpu(),
                        "camera_from_first": relative_camera.clone(),
                        "visible": torch.ones((), dtype=torch.bool),
                        "image_size": crops.image_size[local_index].cpu(),
                        "mask": crops.masks[local_index].cpu(),
                        "prefix_tokens": prefix_tokens[local_index],
                    })
                    if crops.states is not None:
                        camera_tokens_by_view[-1]["image_states"] = crops.states[local_index].cpu()

        # Both requested cross-attention modalities are mandatory for a fresh
        # stage-1 sample.  Failing here avoids silently training the visual
        # adapters with no gradients (which also breaks DDP's reducer).
        if not image_tokens_by_view or len(image_tokens_by_view) != len(camera_tokens_by_view):
            return None

        prepared = PreparedObject(
            object_id=str(record.get("object_id", getattr(dtt_object, "object_id", "object"))),
            mask_id=int(record.get("mask_id", getattr(dtt_object, "mask_id", -1))),
            category=record.get("category", getattr(dtt_object, "category", None)),
            mesh_path=mesh_path,
            partial_da3=partial_da3,
            partial_local=partial_local.float(),
            full_world=full_world,
            full_da3=full_da3.float(),
            full_local=full_local.float(),
            predicted_center_da3=predicted_center.float(),
            true_center_da3=None if true_center is None else true_center.float(),
            partial_scale=torch.as_tensor(partial_scale, dtype=torch.float32),
            rho_s=float(rho_s),
            dino_points_by_view=points_by_view,
            dino_features_by_view=features_by_view,
            dino_visible_by_view=visible_by_view,
            image_tokens_by_view=image_tokens_by_view,
            camera_tokens_by_view=camera_tokens_by_view,
            target_valid=target_valid,
            record=dict(record),
        )
        prepared.geometry_rebase = sample.metadata.get("geometry_rebase", GEOMETRY_REBASE_CONTRACT)
        prepared.world_inverse_view_position = geometry_view
        prepared.true_center_source = "manifest_bbox" if bbox_valid else "sampled_mesh_aabb"
        from multi_view_trellisv2_stage2.coordinates import EmptyGeometryError
        from .target_geometry import mesh_target_coords

        mesh_sample = SimpleNamespace(
            scene=scene_payload, subset=sample.subset,
            first_from_world=first_from_world, dtt_sample=sample,
            metadata={"scene_units_in_meters": scene_units,
                      "gt_camera_from_first": gt_cameras,
                      "gt_intrinsics": gt_intrinsics},
        )
        try:
            prepared.full_voxel_coords = mesh_target_coords(
                mesh_sample, prepared,
                resolution=int(self.config.data.voxel_resolution),
                bound=float(self.config.data.local_clip_bound),
            )
        except EmptyGeometryError:
            return None
        prepared.full_voxel_resolution = int(self.config.data.voxel_resolution)
        prepared.full_voxel_bound = float(self.config.data.local_clip_bound)
        # Use raw full-scene observations, not object crops or clean target
        # cameras. These metadata matrices also produced partial_da3.
        if prepare_spatial_evidence:
            prepared.known_free = depth_known_free(
                torch.as_tensor(sample.metadata["da3_depth"], device=self.device),
                sample.metadata["da3_camera_from_first"],
                sample.metadata["da3_intrinsics"],
                predicted_center,
                partial_scale,
                resolution=int(self.config.data.voxel_resolution),
                bound=float(self.config.data.local_clip_bound),
                margin=float(self.config.data.free_space_margin),
            ).cpu()
        return prepared

    def _sample_once(
        self,
        step: int,
        *,
        scene_id: str | None = None,
        view_count: int | None = None,
        randomize_view_count: bool = False,
        resample_attempt: int = 0,
        single_object: bool = True,
        front3d: bool = False,
        evaluation: bool = False,
    ) -> Stage1SceneSample | None:
        dtt = self.dtt_dataset
        if evaluation:
            dtt = dtt.for_evaluation()
        if front3d:
            from multi_view_trellisv2_common.front3d_training import Front3DTrainingSource

            if self._front3d_source is None:
                self._front3d_source = Front3DTrainingSource(self.config.paths, rank=self.rank)
            try:
                dtt, scene_id = self._front3d_source.prepare(
                    dtt, seed=int(self.config.train.seed), step=int(step),
                    resample_attempt=int(resample_attempt), scene_id=scene_id,
                )
            except ValueError as exc:
                if "has no view with foreground instances" in str(exc):
                    return None
                raise
        try:
            dtt_sample = dtt.sample(
                int(step),
                scene_id=scene_id,
                view_count=1 if front3d else view_count,
                randomize_view_count=False if front3d else randomize_view_count,
                sample_rank=self.rank,
                build_targets=True,
                # A prepared FRONT room has just one frame. Let the outer
                # stage1 retry select another room/view instead of asking DTT
                # to retry the same immutable frame up to 64 times.
                _resample_attempt=64 if front3d else int(resample_attempt),
                **({"view_indices": [0], "apply_boundary_filter": False} if front3d else {}),
            )
        except RuntimeError as exc:
            if front3d and (
                "has no usable objects" in str(exc)
                or "has no foreground instance visible" in str(exc)
            ):
                return None
            raise
        scene = _load_scene(dtt, dtt_sample.scene_id)
        return self.prepare_sample(
            dtt_sample, scene, step=step, single_object=single_object,
            resample_attempt=resample_attempt, front3d=front3d,
        )

    def prepare_sample(
        self, dtt_sample: Any, scene: dict[str, Any], *, step: int,
        single_object: bool = True, resample_attempt: int = 0,
        front3d: bool = False, object_mask_ids: set[int] | None = None,
        object_view_indices: Mapping[int, Sequence[int]] | None = None,
    ) -> Stage1SceneSample | None:
        """Build targets and crops from an already selected DTT observation."""
        frames = _frame_lookup(scene, dtt_sample.view_indices)
        # The first-camera transform is the one used by DTT's target compiler;
        # importing it here avoids an independent interpretation of camera axes.
        from multi_view_trellisv2_common.coordinate_adapter import compile_first_camera_targets

        first_from_world, _, gt_camera_from_first = compile_first_camera_targets(
            frames, str(scene.get("subset") or dtt_sample.subset)
        )
        world_from_first = np.linalg.inv(first_from_world)
        rho_value = dtt_sample.metadata.get("rho_s")
        rho_s = float(rho_value) if rho_value is not None and np.isfinite(float(rho_value)) and float(rho_value) > 0 else 1.0
        predicted = self._predict_centers(dtt_sample)
        if predicted.ndim == 2:
            predicted = predicted.detach().cpu()
        elif predicted.ndim == 3:
            predicted = predicted[0].detach().cpu()
        else:
            raise ValueError(f"center predictor returned unexpected shape {tuple(predicted.shape)}")
        scene_units = float(scene.get("scene", {}).get("units_in_meters", 1.0) or 1.0)
        gt_intrinsics = None
        depth_value = dtt_sample.metadata.get("da3_depth")
        if depth_value is not None:
            try:
                from multi_view_trellisv2_common.coordinate_adapter import compile_camera_intrinsics

                depth_shape = tuple(int(v) for v in torch.as_tensor(depth_value).shape[-2:])
                gt_intrinsics = compile_camera_intrinsics(frames, depth_shape)
            except (ImportError, OSError, ModuleNotFoundError, KeyError, ValueError, AttributeError):
                gt_intrinsics = None
        # Reuse DTT-v2's per-view camera/intrinsic rebase when available.  It
        # depends only on the frames and DA3 metadata, so compile it once per
        # scene draw instead of once per prepared object.  The all-or-nothing
        # fallback below reproduces the previous per-object behaviour exactly:
        # a missing rebase degrades every object to the plain scalar-rho path.
        gt_cameras = None
        da3_cameras = dtt_sample.metadata.get("da3_camera_from_first")
        da3_intrinsics = dtt_sample.metadata.get("da3_intrinsics")
        if not (
            da3_cameras is not None
            and da3_intrinsics is not None
            and gt_intrinsics is not None
        ):
            gt_intrinsics = None
            da3_cameras = da3_intrinsics = None
        else:
            gt_cameras = gt_camera_from_first
        clean_gt_geometry = dtt_sample.metadata.get("geometry_source") in CLEAN_GT_GEOMETRY_SOURCES
        if clean_gt_geometry:
            # Observations already live in the clean first-camera gauge. The
            # legacy DA3 warp would incorrectly move the clean mesh with noise.
            rho_s = 1.0
            gt_cameras = da3_cameras = da3_intrinsics = None
            gt_intrinsics = dtt_sample.metadata["gt_intrinsics"]
        candidates: list[tuple[int, Any, Mapping[str, Any]]] = []
        for index, dtt_object in enumerate(dtt_sample.objects):
            if bool(getattr(dtt_object, "is_background", False)):
                continue  # background is intentionally discarded
            if object_mask_ids is not None and int(dtt_object.mask_id) not in object_mask_ids:
                continue
            record = self._mesh_record(scene, int(getattr(dtt_object, "mask_id", -1)))
            if record is None or bool(record.get("is_background", False)):
                continue
            candidates.append((index, dtt_object, record))
        if single_object:
            # Training consumes exactly one object per step.  Preparing every
            # foreground object (mesh load/sampling, crop rendering, DINO
            # encode) only to discard all but one wastes (N-1)/N of that work.
            # Visit candidates in a step-seeded order and stop at the first
            # usable one: under a uniform shuffle the first success is uniform
            # over usable objects, and a draw still succeeds whenever at least
            # one candidate is usable, so the retry contract is unchanged.
            order = list(range(len(candidates)))
            random.Random(
                int(self.config.train.seed)
                + int(step) * 1000003
                + int(self.rank) * 9176
                + int(resample_attempt) * 104729
            ).shuffle(order)
            candidates = [candidates[position] for position in order]
        objects: list[PreparedObject] = []
        for index, dtt_object, record in candidates:
            prepared = self._prepare_object(
                dtt_object,
                record,
                predicted_local=predicted[index],
                sample=dtt_sample,
                first_from_world=first_from_world,
                world_from_first=world_from_first,
                scene_units=scene_units,
                rho_s=rho_s,
                scene_payload=scene,
                gt_cameras=gt_cameras,
                gt_intrinsics=gt_intrinsics,
                da3_cameras=da3_cameras,
                da3_intrinsics=da3_intrinsics,
                **({"condition_view_indices": [
                    position for position, view in enumerate(dtt_sample.view_indices)
                    if view in object_view_indices[int(record["mask_id"])]]}
                   if object_view_indices is not None else {}),
            )
            if prepared is not None:
                objects.append(prepared)
                if single_object:
                    break
        if not objects:
            return None
        metadata = dict(dtt_sample.metadata)
        metadata.update(
            {
                "data_source": "3DFRONT" if front3d else "formal",
                "source_view_index": (
                    int(scene["source"]["view_index"]) if front3d else -1
                ),
                "stage1_object_candidates": len(candidates),
                "rho_s_used": rho_s,
                "scene_units_in_meters": scene_units,
                "first_from_world": first_from_world.tolist(),
                "world_from_first": world_from_first.tolist(),
                "coordinate_contract": (
                    "world -> clean GT first OpenCV -> predicted-centre local; errors on observations only"
                    if clean_gt_geometry else
                    "world -> first OpenCV -> largest-mask-view GT/DA3 affine -> predicted-centre local; exact same-view inverse"
                ),
                "geometry_rebase": dtt_sample.metadata.get("geometry_rebase", GEOMETRY_REBASE_CONTRACT),
                "selected_view_indices": [int(v) for v in dtt_sample.view_indices],
                "foreground_background_discarded": True,
                # Retain the camera gauge needed to invert the exact
                # per-view DA3/GT rebase during visual evaluation.
                "gt_camera_from_first": np.asarray(gt_camera_from_first),
                "gt_intrinsics": None if gt_intrinsics is None else np.asarray(gt_intrinsics),
            }
        )
        return Stage1SceneSample(
            scene_id=dtt_sample.scene_id,
            subset=dtt_sample.subset,
            view_indices=tuple(int(v) for v in dtt_sample.view_indices),
            objects=objects,
            dtt_sample=dtt_sample,
            scene=scene,
            frames=frames,
            first_from_world=first_from_world,
            world_from_first=world_from_first,
            metadata=metadata,
        )

    def sample(
        self,
        step: int,
        *,
        scene_id: str | None = None,
        view_count: int | None = None,
        randomize_view_count: bool = False,
        single_object: bool = True,
        mix_front3d: bool = False,
        evaluation: bool = False,
    ) -> Stage1SceneSample:
        """Prepare one usable draw, deterministically retrying bad scenes.

        DTT can produce a valid geometry sample whose foreground objects are
        nevertheless unusable for this experiment (for example, no cropped
        image condition or no mesh points inside the supervision cube).  Such
        a recoverable draw must not terminate an entire DDP job.  Advancing
        DTT's resample-attempt seed changes the scene/view draw while keeping
        the step's view-count bucket intact.  An explicit ``scene_id`` remains
        fixed, but its selected views may be retried.

        With ``single_object=True`` (the training default) only the first
        usable foreground object of a step-seeded candidate order is prepared;
        callers that need every usable object of the scene (visual evaluation)
        must pass ``single_object=False``.
        """

        # Explicit evaluation uses its own probability and RNG stream.
        # Stage2/3 retain their sampling policy; explicit scene IDs take priority.
        probability = (float(self.config.train.eval_front3d_probability) if evaluation
                       else float(self.config.data.front3d_probability) if mix_front3d else 0.0)
        front3d = bool(scene_id and scene_id.startswith("3DFRONT__"))
        if (mix_front3d or evaluation) and scene_id is None:
            from multi_view_trellisv2_common.front3d_training import choose_front3d

            front3d = choose_front3d(
                probability,
                seed=int(self.config.train.seed), step=int(step), rank=self.rank,
                purpose="evaluation" if evaluation else "train",
            )
        rejected_scenes: list[str] = []
        for attempt in range(MAX_SAMPLE_ATTEMPTS):
            sample = self._sample_once(
                step,
                scene_id=scene_id,
                view_count=1 if front3d else view_count,
                randomize_view_count=False if front3d else randomize_view_count,
                resample_attempt=attempt,
                single_object=single_object,
                **({"front3d": True} if front3d else {}),
                **({"evaluation": True} if evaluation and not front3d else {}),
            )
            if sample is not None:
                sample.metadata["front3d_probability"] = (
                    probability if (mix_front3d or evaluation) else 0.0
                )
                sample.metadata["sampling_purpose"] = "evaluation" if evaluation else "train"
                if attempt:
                    sample.metadata["stage1_resample_attempt"] = attempt
                    sample.metadata["stage1_rejected_scenes"] = tuple(rejected_scenes)
                return sample

            # _sample_once has successfully loaded a DTT draw, so recover its
            # chosen id without changing its return type merely for logging.
            # For explicit-scene evaluation the requested id is exact.
            rejected_scenes.append(str(scene_id) if scene_id is not None else "<draw>")

        requested = f"scene {scene_id!r}" if scene_id is not None else "a training scene"
        raise RuntimeError(
            f"Could not prepare {requested} with usable foreground 3D and image "
            f"conditions after {MAX_SAMPLE_ATTEMPTS} deterministic attempts "
            f"(step={int(step)}, rank={self.rank}, view_count={view_count})"
        )


__all__ = ["MAX_SAMPLE_ATTEMPTS", "PreparedObject", "Stage1Dataset", "Stage1SceneSample"]
