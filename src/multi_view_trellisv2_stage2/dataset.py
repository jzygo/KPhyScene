"""Stage2 targets and conditions in the pipeline's unchanged Stage1 frame."""

from __future__ import annotations

from typing import Any

import torch

from multi_view_trellisv2_stage1.dataset import (
    MAX_SAMPLE_ATTEMPTS,
    PreparedObject,
    Stage1Dataset,
    Stage1SceneSample,
)

from .config import ExperimentConfig
from .coarse_geometry import STAGE1_LOCAL_FRAME_CONTRACT, attach_stage1_frame


class _Stage2PreparationDataset(Stage1Dataset):
    """Reuse DTT, calibrated geometry, image crops and local spatial evidence."""

    def _prepare_object(self, *args, **kwargs):
        obj = super()._prepare_object(*args, **kwargs, prepare_spatial_evidence=False)
        return None if obj is None else attach_stage1_frame(obj)


class Stage2Dataset:
    """Stage2 adapter retaining Stage1 observations, frame and coarse cells.

    Shape SLat targets are deliberately not built here.  They are expensive
    O-Voxel encodings and are loaded through :mod:`shape_cache`, allowing the
    DTT/DA3/DINO sampling path and target preparation to be tested separately.

    ``sample(..., mix_front3d=True)`` mixes native 3DFRONT rooms using the
    training probability. ``evaluation=True`` uses the evaluation probability.
    Stage1's shared reader takes RGB from rerender and forces one view for
    every 3DFRONT draw, including explicit scene IDs.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        device: torch.device | str | None = None,
        dtt_dataset: Any | None = None,
        center_predictor: Any | None = None,
        rank: int = 0,
    ) -> None:
        self.config = config
        self.base = _Stage2PreparationDataset(
            config,
            device=device,
            dtt_dataset=dtt_dataset,
            center_predictor=center_predictor,
            rank=rank,
        )

    def __len__(self) -> int:
        return len(self.base)

    def sample(self, *args: Any, **kwargs: Any) -> Stage1SceneSample:
        sample = self.base.sample(*args, **kwargs)
        sample.metadata["stage"] = "shape_slat_stage2"
        sample.metadata["stage2_shape_resolution"] = int(
            self.config.data.shape_resolution
        )
        sample.metadata["stage2_flow_resolution"] = int(
            self.config.data.flow_resolution
        )
        sample.metadata["stage2_mesh_clip_epsilon"] = float(self.config.data.mesh_clip_epsilon)
        sample.metadata["stage2_coordinate_contract"] = STAGE1_LOCAL_FRAME_CONTRACT
        sample.metadata["target_frame_contract"] = STAGE1_LOCAL_FRAME_CONTRACT
        return sample

    def close(self) -> None:
        """Release this rank's temporary 3DFRONT scene."""
        if self.base._front3d_source is not None:
            self.base._front3d_source.close()


Stage2SceneSample = Stage1SceneSample

__all__ = [
    "MAX_SAMPLE_ATTEMPTS", "PreparedObject", "Stage2Dataset",
    "Stage2SceneSample",
]
