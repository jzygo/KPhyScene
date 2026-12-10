"""Explicit per-process inference resources; ordinary pipeline calls stay scoped.

Factories run under fork_rng so cold/warm model construction cannot change the
sampling stream. Cache keys must include the checkpoint/model configuration.
"""
from contextlib import contextmanager
import time

class InferenceResources:
    def __init__(self, *, retain=True, device=None, fused_norm=False):
        self.retain = retain
        self.device = device
        self.fused_norm = fused_norm
        self.accelerations = {}
        self.resources = {}
        self.loads = {}
        self.load_seconds = {}
        self.hits = {}

    def get(self, key, factory):
        if key in self.resources:
            self.hits[key] = self.hits.get(key, 0) + 1
            return self.resources[key]
        import torch
        devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
        started = time.perf_counter()
        with torch.random.fork_rng(devices=devices):
            value = factory()
        self.loads[key] = self.loads.get(key, 0) + 1
        self.load_seconds[key] = self.load_seconds.get(key, 0.) + time.perf_counter() - started
        if self.retain:
            self.resources[key] = value
        return value

    @property
    def resident(self):
        return self.retain

    def stats(self):
        return dict(retain=self.retain, loads=dict(self.loads), hits=dict(self.hits),
                    load_seconds=dict(self.load_seconds), accelerations=dict(self.accelerations))

    def clear(self):
        self.resources.clear()
