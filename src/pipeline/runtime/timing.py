"""Timing around model calls, excluding loading and I/O."""
from __future__ import annotations
from typing import Any
from contextlib import contextmanager
import time

def _synchronize_for_timing(device: Any) -> None:
    """Fence CUDA work so wall-clock inference timings include GPU kernels."""

    if getattr(device, "type", None) != "cuda":
        return
    import torch

    torch.cuda.synchronize(device)


class _InferenceTimer:
    """Accumulate only explicitly marked model-inference sections."""

    def __init__(self, device: Any):
        self.device = device
        self._durations: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str):
        _synchronize_for_timing(self.device)
        started = time.perf_counter()
        try:
            yield
        finally:
            _synchronize_for_timing(self.device)
            elapsed = time.perf_counter() - started
            self._durations[name] = self._durations.get(name, 0.0) + elapsed

    @property
    def total_seconds(self) -> float:
        return float(sum(self._durations.values()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "inference_seconds": self.total_seconds,
            "inference_breakdown_seconds": {
                name: float(seconds)
                for name, seconds in self._durations.items()
            },
        }


class _TimedInferenceModel:
    """Proxy the few dataset model calls that happen during observation prep."""

    def __init__(self, model: Any, timer: _InferenceTimer, name: str):
        self._model = model
        self._timer = timer
        self._name = name

    def __call__(self, *args: Any, **kwargs: Any):
        with self._timer.measure(self._name):
            return self._model(*args, **kwargs)

    def infer(self, *args: Any, **kwargs: Any):
        with self._timer.measure(self._name):
            return self._model.infer(*args, **kwargs)

    def encode_with_anchors(self, *args: Any, **kwargs: Any):
        with self._timer.measure(self._name):
            return self._model.encode_with_anchors(*args, **kwargs)

    def trellis_tokens(self, *args: Any, **kwargs: Any):
        with self._timer.measure(self._name):
            return self._model.trellis_tokens(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

