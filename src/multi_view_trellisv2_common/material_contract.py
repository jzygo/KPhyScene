"""Shared, dependency-free rules for recorded Blender RGB materials."""
from __future__ import annotations

SEMANTIC_PBR_POLICY = "blender_semantic_pbr_v1"
SOURCE_PBR_POLICY = "source_asset_pbr"


def semantic_pbr_values(
    label: str, roughness: float, metallic: float, *,
    roughness_linked: bool = False, metallic_linked: bool = False,
) -> tuple[float, float]:
    """Replay the existing RGB recipe; linked inputs retain their source values."""
    if roughness_linked:
        return roughness, metallic
    label = label.lower()
    if "mirror" in label:
        return 0.04, metallic if metallic_linked else 1.0
    if any(token in label for token in ("carpet", "fabric", "wall", "ceiling")):
        return 0.78, metallic
    if "floor" in label:
        return 0.58, metallic
    if any(token in label for token in ("metal", "stove", "oven", "heater")):
        return 0.32, metallic
    return min(roughness, 0.62), metallic


def recorded_material_policy(scene: dict) -> str:
    """Resolve both direct and reused RGB provenance, rejecting contradictions.

    Historical renderer manifests have counts but no version field. Their
    positive processed_materials count identifies the existing v1 recipe.
    Missing records are not evidence that an edit was applied.
    """
    records = []
    reuse = scene.get("reuse") or {}
    records.append(("reuse.source_material_settings", reuse.get("source_material_settings")))
    records.append(("material_settings", scene.get("material_settings")))
    for i, frame in enumerate(scene.get("frames") or ()):
        records.append((f"frames[{i}].rgb.material_settings", (frame.get("rgb") or {}).get("material_settings")))
        records.append((f"frames[{i}].material_settings", frame.get("material_settings")))
    policies = {}
    for location, settings in records:
        if not settings or "processed_materials" not in settings:
            continue
        version = settings.get("semantic_pbr_policy", SEMANTIC_PBR_POLICY)
        if version != SEMANTIC_PBR_POLICY:
            raise ValueError(f"unsupported RGB material policy at {location}: {version}")
        policies[location] = (SEMANTIC_PBR_POLICY if int(settings["processed_materials"]) > 0
                              else SOURCE_PBR_POLICY)
    if len(set(policies.values())) > 1:
        raise ValueError(f"conflicting RGB material provenance: {policies}")
    return next(iter(policies.values()), SOURCE_PBR_POLICY)
