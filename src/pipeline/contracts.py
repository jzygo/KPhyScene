"""Dataset, method input and reconstruction contracts; no model imports."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Protocol
from dataclasses import dataclass, field

@dataclass(frozen=True)
class SceneTask:
    ordinal: int
    scene_id: str
    view_count: int
    seed: int
    view_selection: str = "region"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": int(self.ordinal),
            "scene_id": self.scene_id,
            "view_count": int(self.view_count),
            "seed": int(self.seed),
            "view_selection": self.view_selection,
        }



@dataclass(frozen=True)
class InputRequirements:
    """Only requested model modalities are prepared; evaluation owns GT meshes."""
    modalities: frozenset[str] = frozenset({"rgb", "depth", "instances"})
    max_views: int | None = None

    def __post_init__(self):
        unknown = self.modalities - {"rgb", "depth", "instances"}
        if unknown:
            raise ValueError(f"unsupported model inputs: {sorted(unknown)}")
        if self.max_views is not None and self.max_views < 1:
            raise ValueError("max_views must be positive")


@dataclass
class SceneInput:
    """Selected source records. GT meshes remain on disk until evaluation."""
    scene_id: str
    subset: str
    root: Path
    scene: dict[str, Any]
    frames: list[dict[str, Any]]
    selection: dict[str, Any] | None

    @property
    def source_subset(self) -> str:
        """The manifest's dataset label governs camera and mesh conventions."""
        return self.scene.get("subset") or self.subset

    @property
    def view_indices(self):
        return tuple(int(frame["view_index"]) for frame in self.frames)


@dataclass
class MethodInputs:
    source: SceneInput
    rgb: Any = None             # uint8 [V,H,W,3], only if requested
    depth: Any = None           # DepthObservation, only if requested
    instances: Any = None       # integer [V,H,W], only if requested


@dataclass
class MethodContext:
    config: Any
    task: SceneTask
    scene_dir: Path
    device: Any
    timer: Any
    physical_gpu: int


@dataclass
class Reconstruction:
    """World GLBs; FIRE3D assigns GT identities after inference and alignment."""
    records: list[dict[str, Any]]
    preparation: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, Any] = field(default_factory=dict)
    evaluation_metadata: dict[str, Any] = field(default_factory=dict)


# Methods expose requirements plus run(inputs, context) -> Reconstruction.
# The registry imports each implementation lazily, after scene selection.


class ReconstructionMethod(Protocol):
    def run(self, inputs: MethodInputs, context: MethodContext) -> Reconstruction: ...
