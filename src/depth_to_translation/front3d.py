"""Native render/rerender inputs and complete-mesh bbox targets for DTT training."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import DepthToTranslationConfig

if TYPE_CHECKING:
    from .data import DepthTranslationDataset, SceneSample


def add_bbox_targets(scene: dict[str, Any]) -> None:
    """Use all complete GLB vertices, never sampled surfaces/visible clouds.

    The native adapter supplies the Y-up -> Z-up pose; the mesh loader
    flattens GLB node transforms first. Bboxes remain in source world units,
    as expected by DTT's world -> GT camera -> DA3 -> partial-local path.
    Unusable object geometry is recorded without a target; it must never
    become a guessed/zero centre label. Dependency errors still propagate.
    """
    from multi_view_trellisv2_stage1.geometry import load_mesh_arrays, transform_points
    from .data import _normalize_background_record

    for record in scene["objects"]:
        if _normalize_background_record(record)["is_background"]:
            continue
        try:
            vertices, _ = load_mesh_arrays(record["model"]["path"])
            pose = np.asarray(record["world_from_canonical_model_dataset_z_up"], dtype=np.float64)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("invalid world pose")
            if not np.allclose(pose[3], [0., 0., 0., 1.]):
                raise ValueError("world pose must be affine")
            if not len(vertices) or not np.isfinite(vertices).all():
                raise ValueError("complete mesh contains invalid vertices")
            world = np.asarray(transform_points(vertices, pose), dtype=np.float64)
            low, high = world.min(axis=0), world.max(axis=0)
            center, extent = (low + high) * 0.5, high - low
            if not np.isfinite(center).all() or not np.isfinite(extent).all() or extent.max() <= 1e-8:
                raise ValueError("complete mesh bbox is nonfinite or degenerate")
        except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
            record.pop("bbox_9dof_dataset_z_up", None)
            record["target_skip_reason"] = (
                f"Cannot calculate 3DFRONT bbox center: {scene['scene_id']} "
                f"object={record.get('object_id')}: {exc}"
            )
            continue
        record["bbox_9dof_dataset_z_up"] = np.concatenate((center, extent, np.zeros(3))).tolist()
        record["target_center_source"] = "complete_mesh_world_aabb"


class Front3DTranslationSource:
    def __init__(self, config: DepthToTranslationConfig, *, rank: int) -> None:
        self.config = config
        self.rank = int(rank)
        self._scene_ids: list[str] | None = None
        self._rgb_variants: dict[str, tuple[str, ...]] = {}

    @property
    def scene_ids(self) -> list[str]:
        if self._scene_ids is None:
            # Use the same native instance/camera contract as multi_view_trellisv2_stage1,
            # accepting either paired RGB variant for each room.
            from pipeline.datasets.front3d import _locations, _objects

            render_root = Path(self.config.front3d_render_root).expanduser().resolve()
            scene_root = Path(self.config.front3d_scene_root).expanduser().resolve()
            for root in (render_root, scene_root):
                if not root.is_dir():
                    raise FileNotFoundError(f"3DFRONT root does not exist: {root}")
            excluded: set[str] = set()
            if self.config.front3d_test_room_ids:
                rooms = json.loads(Path(self.config.front3d_test_room_ids).expanduser().read_text())
                if not isinstance(rooms, list) or not all(isinstance(room, str) for room in rooms):
                    raise ValueError("front3d_test_room_ids must contain a JSON list of room IDs")
                excluded = set(rooms)
            scenes = []
            for meta_path in sorted(render_root.glob("*/*/meta.json")):
                relative = meta_path.parent.relative_to(render_root)
                if relative.as_posix() in excluded:
                    continue
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                variants = tuple(
                    variant for variant in ("render", "rerender")
                    if _locations(meta_path.parent, metadata, variant)
                )
                if variants and _objects(scene_root / relative):
                    scene_id = "3DFRONT__" + "__".join(relative.parts)
                    scenes.append(scene_id)
                    self._rgb_variants[scene_id] = variants
            if not scenes:
                raise RuntimeError("No eligible 3DFRONT training rooms with paired render or rerender RGB")
            self._scene_ids = scenes
        return self._scene_ids

    def sample(
        self, shared: DepthTranslationDataset, step: int, *, synchronize_cuda: bool = False,
    ) -> SceneSample:
        from pipeline.datasets.front3d import DISTANCE_UNIT, prepare_scene
        from .data import DepthTranslationDataset

        rng = random.Random(f"dtt-front3d:{self.config.seed}:{step}:{self.rank}")
        scene_id = rng.choice(self.scene_ids)
        rgb_variant = rng.choice(self._rgb_variants[scene_id])
        scratch = Path(self.config.output_dir).expanduser() / "dtt_cache" / "front3d_translation"
        scratch.mkdir(parents=True, exist_ok=True)
        # Sample tensors and RGB/masks are self-contained. Per-draw staging
        # can be removed immediately, including on errors or during prefetch.
        with TemporaryDirectory(prefix=f"rank_{self.rank}_", dir=scratch) as tmp:
            root = prepare_scene(
                self.config, scene_id, Path(tmp), seed=rng.randrange(2**63),
                view_count=1, rgb_variant=rgb_variant,
            )
            manifest = root / "scene_result.json"
            scene = json.loads(manifest.read_text(encoding="utf-8"))
            add_bbox_targets(scene)
            manifest.write_text(json.dumps(scene, indent=2, allow_nan=False), encoding="utf-8")
            config = deepcopy(shared.config)
            config.dataset_root = str(root.parent)
            config.index_path = str(root.parent / "scene_index.json")
            config.subsets = ("3DFRONT",)
            config.min_views = 1
            config.view_buckets = (1,)
            config.front3d_probability = 0.0
            config.__post_init__()
            shared._ensure_models()
            dataset = DepthTranslationDataset(
                config, device=shared.device, require_depth=True,
                da3=shared.da3, vecsetx=shared.vecsetx, dino=shared.dino,
            )
            sample = dataset.sample(
                step, scene_id=scene_id, view_indices=[0], view_count=1,
                sample_rank=self.rank, build_targets=True, apply_boundary_filter=False,
                _resample_attempt=64, _synchronize_cuda=synchronize_cuda,
            )
            if bool(sample.target_valid[sample.object_is_background].any()):
                raise RuntimeError(f"3DFRONT background must not have center supervision: {scene_id}")
            sample.metadata.update(
                source_view_index=int(scene["source"]["view_index"]),
                source_rgb=scene["source"]["rgb"],
                target_center_source="complete_mesh_world_aabb",
                bbox_centers_world={
                    str(obj["mask_id"]): obj["bbox_9dof_dataset_z_up"][:3]
                    for obj in scene["objects"] if "bbox_9dof_dataset_z_up" in obj
                },
                distance_unit=DISTANCE_UNIT,
                physical_scale_available=False,
                position_units=DISTANCE_UNIT,
                target_units="clean_GT_first_camera_local_normalized",
            )
            return sample
