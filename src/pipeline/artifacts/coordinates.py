"""Auditable similarity and camera-gauge transforms used by inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

import numpy as np
import torch

from multi_view_trellisv2_stage1.geometry import da3_first_to_world


TRELLIS_OBJECT_SPACE_EXTENT = 0.99999


@dataclass(frozen=True)
class CoarseObjectFrame:
    """Local frame, either stage1 space or a generated-geometry AABB frame.

    ``stage1_local`` is mapped to object space with
    ``(p - center_stage1_local) * stage1_to_object_scale``. In DA3-first
    coordinates the equivalent map is
    ``(p - center_da3) * da3_to_object_scale``.
    """

    lower_stage1_local: tuple[float, float, float]
    upper_stage1_local: tuple[float, float, float]
    center_stage1_local: tuple[float, float, float]
    center_da3: tuple[float, float, float]
    max_extent_stage1_local: float
    stage1_to_object_scale: float
    da3_to_object_scale: float
    stage1_partial_scale_da3: float
    stage1_voxel_size: float = 0.0
    target_extent: float = TRELLIS_OBJECT_SPACE_EXTENT

    @classmethod
    def from_stage1(
        cls, *, predicted_center_da3: Any, partial_scale_da3: Any,
        voxel_size: float,
    ) -> "CoarseObjectFrame":
        """Keep stage1 coordinates unchanged; retain the DA3 inverse for export."""
        center = torch.as_tensor(predicted_center_da3).detach().cpu().reshape(3)
        scale = float(torch.as_tensor(partial_scale_da3).reshape(()))
        if not bool(torch.isfinite(center).all()) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("stage1 center/partial scale must be finite and scale positive")
        return cls(
            lower_stage1_local=(-0.5, -0.5, -0.5),
            upper_stage1_local=(0.5, 0.5, 0.5),
            center_stage1_local=(0.0, 0.0, 0.0),
            center_da3=tuple(center.tolist()),
            max_extent_stage1_local=1.0,
            stage1_to_object_scale=1.0,
            da3_to_object_scale=1.0 / scale,
            stage1_partial_scale_da3=scale,
            stage1_voxel_size=float(voxel_size),
            target_extent=1.0,
        )

    @classmethod
    def from_generated(
        cls,
        generated_stage1_local: Any,
        *,
        predicted_center_da3: Any,
        partial_scale_da3: float | torch.Tensor,
        voxel_size: float = 0.0,
        target_extent: float = TRELLIS_OBJECT_SPACE_EXTENT,
    ) -> "CoarseObjectFrame":
        points = np.asarray(
            torch.as_tensor(generated_stage1_local).detach().cpu(), dtype=np.float64
        ).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) == 0:
            raise ValueError("stage1 generated geometry is empty")
        voxel_size = float(voxel_size)
        if not np.isfinite(voxel_size) or voxel_size < 0.0:
            raise ValueError("stage1 voxel size must be finite and non-negative")
        # The decoded samples are voxel centres.  When their size is known,
        # frame the occupied voxel cells rather than only their centres so the
        # outer half-voxels are not clipped by object-space normalization.
        half_voxel = voxel_size * 0.5
        lower = points.min(axis=0) - half_voxel
        upper = points.max(axis=0) + half_voxel
        extent = float((upper - lower).max())
        if not np.isfinite(extent) or extent <= 1.0e-8:
            raise ValueError(f"stage1 generated AABB is degenerate: {extent}")
        partial_scale = float(torch.as_tensor(partial_scale_da3).reshape(()))
        if not np.isfinite(partial_scale) or partial_scale <= 0.0:
            raise ValueError("stage1 partial scale must be finite and positive")
        center_local = (lower + upper) * 0.5
        predicted = np.asarray(
            torch.as_tensor(predicted_center_da3).detach().cpu(), dtype=np.float64
        ).reshape(3)
        center_da3 = predicted + center_local * partial_scale
        stage1_scale = float(target_extent) / extent
        return cls(
            lower_stage1_local=tuple(float(v) for v in lower),
            upper_stage1_local=tuple(float(v) for v in upper),
            center_stage1_local=tuple(float(v) for v in center_local),
            center_da3=tuple(float(v) for v in center_da3),
            max_extent_stage1_local=extent,
            stage1_to_object_scale=stage1_scale,
            da3_to_object_scale=stage1_scale / partial_scale,
            stage1_partial_scale_da3=partial_scale,
            stage1_voxel_size=voxel_size,
            target_extent=float(target_extent),
        )

    def stage1_to_object(self, points: Any) -> torch.Tensor:
        value = torch.as_tensor(points, dtype=torch.float32)
        center = torch.tensor(self.center_stage1_local, device=value.device)
        return (value - center) * float(self.stage1_to_object_scale)

    def da3_to_object(self, points: Any) -> torch.Tensor:
        value = torch.as_tensor(points, dtype=torch.float32)
        center = torch.tensor(self.center_da3, device=value.device)
        return (value - center) * float(self.da3_to_object_scale)

    def object_to_da3(self, points: Any) -> torch.Tensor:
        value = torch.as_tensor(points, dtype=torch.float32)
        center = torch.tensor(self.center_da3, device=value.device)
        return value / float(self.da3_to_object_scale) + center

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.inference_mode()
def conservative_transform_occupancy(
    occupancy: Any,
    frame: CoarseObjectFrame,
    *,
    output_resolution: int | None = None,
) -> torch.Tensor:
    """Transform a stage-1 occupancy volume into the normalized object frame.

    Unlike point re-voxelization, this treats every active sample as an
    occupied voxel *cell*.  Each target cell is sampled just inside all eight
    corners and is active when any corner maps to an active source cell.  The
    transform is axis-aligned and isotropic, so this is a conservative cover
    for the non-contracting AABB normalization used by ``CoarseObjectFrame``.

    Both input and output follow the pipeline's ``[B,1,x,y,z]`` convention.
    One frame describes one object, therefore the input batch size must be 1.
    """

    import torch.nn.functional as F

    value = torch.as_tensor(occupancy)
    if value.ndim != 5 or value.shape[0] != 1 or value.shape[1] != 1:
        raise ValueError(
            "occupancy must have shape [1,1,R,R,R], got "
            f"{tuple(value.shape)}"
        )
    source_shape = tuple(int(size) for size in value.shape[-3:])
    if len(set(source_shape)) != 1:
        raise ValueError(f"occupancy must be cubic, got {source_shape}")
    resolution = int(output_resolution or source_shape[0])
    if resolution < 1:
        raise ValueError("output_resolution must be positive")
    scale = float(frame.stage1_to_object_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("stage1-to-object scale must be finite and positive")
    if scale < 1.0 - 1.0e-4:
        raise ValueError(
            "conservative corner sampling requires a non-contracting frame, "
            f"got scale={scale}"
        )

    source = value.to(dtype=torch.float32)
    axis = (
        (torch.arange(resolution, device=source.device, dtype=torch.float32) + 0.5)
        / float(resolution)
        - 0.5
    )
    object_x, object_y, object_z = torch.meshgrid(axis, axis, axis, indexing="ij")
    center = torch.as_tensor(
        frame.center_stage1_local, device=source.device, dtype=torch.float32
    )
    result = torch.zeros(
        (1, 1, resolution, resolution, resolution),
        device=source.device,
        dtype=source.dtype,
    )
    # Stay just inside each target cell so a zero-volume face contact is not
    # counted as occupancy.  grid_sample expects its last coordinate in W,H,D
    # order, whereas pipeline volumes are indexed x,y,z (D,H,W).
    half_cell = (0.5 - 1.0e-4) / float(resolution)
    for dx, dy, dz in product((-half_cell, half_cell), repeat=3):
        source_x = (object_x + dx) / scale + center[0]
        source_y = (object_y + dy) / scale + center[1]
        source_z = (object_z + dz) / scale + center[2]
        grid = torch.stack((source_z, source_y, source_x), dim=-1).unsqueeze(0) * 2.0
        sampled = F.grid_sample(
            source,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )
        result = torch.maximum(result, sampled)
    return result


def affine_object_to_world(
    frame: CoarseObjectFrame,
    *,
    world_from_first: Any,
    rho: float,
    gt_camera_from_first: Any | None,
    gt_intrinsics: Any | None,
    da3_camera_from_first: Any | None,
    da3_intrinsics: Any | None,
    view_index: int,
    geometry_rebase: str | None = None,
) -> np.ndarray:
    """Return the exact affine inverse used to place a generated GLB in world.

    The DA3/GT intrinsic rebase is affine for a fixed selected view. Evaluating
    the origin and three unit axes avoids duplicating its matrix algebra.
    """

    basis_local = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    basis_da3 = frame.object_to_da3(basis_local).double()
    if geometry_rebase == "clean_gt_first_camera_v1":
        # Calibration already put observations in this frame; never fit again.
        rho = 1.0
        gt_camera_from_first = gt_intrinsics = da3_camera_from_first = da3_intrinsics = None
    world = da3_first_to_world(
        basis_da3,
        world_from_first,
        rho=float(rho),
        gt_camera_from_first=gt_camera_from_first,
        gt_intrinsics=gt_intrinsics,
        da3_camera_from_first=da3_camera_from_first,
        da3_intrinsics=da3_intrinsics,
        view_index=int(view_index),
    )
    values = np.asarray(torch.as_tensor(world).detach().cpu(), dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = values[0]
    matrix[:3, :3] = (values[1:] - values[0]).T
    return matrix


__all__ = [
    "CoarseObjectFrame", "TRELLIS_OBJECT_SPACE_EXTENT",
    "affine_object_to_world",
    "conservative_transform_occupancy",
]
