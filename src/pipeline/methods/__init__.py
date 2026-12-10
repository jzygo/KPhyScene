"""Lazy method registry: new methods implement requirements and run()."""
from importlib import import_module
from pipeline.contracts import InputRequirements, ReconstructionMethod

# Keep selection/dry-run independent of model libraries and checkpoints.
METHODS = {
    "ours": ("pipeline.methods.ours.adapter", InputRequirements()),
    "fire3d": ("pipeline.methods.fire3d.adapter", InputRequirements(frozenset({"rgb", "depth"}))),
    "holoscene": ("pipeline.methods.holoscene.adapter", InputRequirements()),
    "midi": ("pipeline.methods.midi.adapter", InputRequirements(frozenset({"rgb", "instances"}), max_views=1)),
    "scenegen": ("pipeline.methods.scenegen.adapter", InputRequirements(frozenset({"rgb", "instances"}))),
    "three_d_fixer": ("pipeline.methods.three_d_fixer.adapter", InputRequirements(max_views=1)),
    "codex": ("pipeline.methods.codex.adapter", InputRequirements()),
}


def requirements(name: str) -> InputRequirements:
    try:
        return METHODS[name][1]
    except KeyError:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(METHODS)}") from None


def load_method(name: str) -> ReconstructionMethod:
    requirements(name)
    return import_module(METHODS[name][0])
