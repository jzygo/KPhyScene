"""Shared category normalization and background filtering."""

from __future__ import annotations

import re


_PROCEDURAL_FACTORY_CATEGORIES = (
    (re.compile(r"^box\s*comforter\s*factory\(\d+\)$"), "comforter"),
    (re.compile(r"^comforter\s*factory\(\d+\)$"), "comforter"),
    (re.compile(r"^coffee\s*table\s*factory\(\d+\)$"), "coffee table"),
    (re.compile(r"^side\s*table\s*factory\(\d+\)$"), "side table"),
)
SEMANTIC_BACKGROUND_CATEGORIES = frozenset(
    {
        "arch",
        "balcony",
        "banister",
        "baseboard",
        "beam",
        "blinds",
        "blackboard",
        "calendar",
        "ceiling",
        "column",
        "divider",
        "door",
        "doorframe",
        "doorway",
        "duct",
        "fence",
        "floor",
        "frame",
        "garage door",
        "hook",
        "jalousie",
        "ledge",
        "light",
        "map",
        "molding",
        "panel",
        "partition",
        "pillar",
        "picture",
        "poster",
        "rail",
        "ridge",
        "sign",
        "socket",
        "steps",
        "structure",
        "support",
        "switch",
        "thermostat",
        "vent",
        "ventilation",
        "wall",
        "window",
        "window frame",
    }
)


def normalize_category(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"Category labels must be strings or null, got {type(value).__name__}")
    value = value.strip().lower().replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+", " ", value)
    # Collapse known Infinigen classes with per-instance factory IDs.
    compact_camel = {
        "boxcomforterfactory": "box comforter factory",
        "comforterfactory": "comforter factory",
        "coffeetablefactory": "coffee table factory",
        "sidetablefactory": "side table factory",
    }
    match = re.fullmatch(r"([a-z ]+)(\(\d+\))", value)
    if match is not None:
        prefix = compact_camel.get(match.group(1), match.group(1))
        value = prefix + match.group(2)
    for pattern, canonical in _PROCEDURAL_FACTORY_CATEGORIES:
        if pattern.fullmatch(value):
            return canonical
    return value


def is_semantic_background_category(value: str | None) -> bool:
    """Return whether an object category is treated as scene background."""
    return normalize_category(value) in SEMANTIC_BACKGROUND_CATEGORIES
