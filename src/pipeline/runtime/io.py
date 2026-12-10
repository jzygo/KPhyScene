"""Small shared artifact helpers."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
import os
import json
import shutil
import numpy as np

def _safe_name(value: Any) -> str:
    text = "".join(character if character.isalnum() or character in "-_" else "_" for character in str(value))
    return text.strip("_") or "object"


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _save_selected_rgb(scene_dir: Path, frames: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = scene_dir / "selected_rgb"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for frame in frames:
        view_index = int(frame["view_index"])
        rgb_record = frame.get("rgb", {})
        source = Path(str(rgb_record.get("path") if isinstance(rgb_record, Mapping) else rgb_record))
        destination = output / f"view_{view_index:04d}.png"
        if not source.is_file():
            raise FileNotFoundError(f"selected RGB does not exist: {source}")
        shutil.copy2(source, destination)
        records.append(
            {
                "view_index": view_index,
                "source": str(source),
                "selected_rgb": str(destination),
            }
        )
    return records


def _save_selected_masks(scene_dir: Path, sample: Any) -> list[str | None]:
    """Persist selected-view instance IDs for comparison and render repair."""

    metadata = getattr(getattr(sample, "dtt_sample", None), "metadata", {})
    masks = metadata.get("selected_masks") if isinstance(metadata, Mapping) else None
    if masks is None:
        # Keep render-only/legacy callers compatible with manifests that do
        # not carry instance masks; fresh pipeline samples always do.
        return [None for _ in sample.frames]
    masks = np.asarray(masks)
    if masks.ndim != 3 or int(masks.shape[0]) != len(sample.frames):
        raise ValueError(
            "selected instance masks must have shape [views,H,W] matching frames, "
            f"got {masks.shape} for {len(sample.frames)} frames"
        )
    output = scene_dir / "selected_masks"
    output.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for position, frame in enumerate(sample.frames):
        mask = np.asarray(masks[position])
        if mask.ndim != 2:
            raise ValueError(
                f"selected instance mask {position} must have shape [H,W], got {mask.shape}"
            )
        path = output / f"view_{int(frame['view_index']):04d}.npy"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, mask, allow_pickle=False)
        os.replace(temporary, path)
        paths.append(str(path))
    return paths

