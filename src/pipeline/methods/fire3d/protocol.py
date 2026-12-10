"""Released Fire3D protocol, with explicit local overrides and weight paths."""
import json
from pathlib import Path
from pipeline.config import merge_config

def make_protocol(config, view_count=1):
    material = not config.inference.skip_material_inference
    path = config.fire3d.protocol if view_count == 1 else config.fire3d.multiview_protocol
    protocol = json.loads(Path(path).read_text())
    protocol = merge_config(protocol, config.fire3d.protocol_overrides)
    # Retain release defaults, including predicted masks, room fitting, batches,
    # seed, and wall alignment. Only explicit geometry-only runs change decode.
    recon = protocol["reconstruction"]
    if not material or recon.get("predict_appearance") is False:
        recon["predict_appearance"] = material
        recon["geometry_stage"]["mesh_decode"] = not material
    if "instance_mask_override" in recon.get("conditioning", {}):
        raise ValueError("Fire3D uses official predicted masks; instance_mask_override is unsupported")
    if view_count > 1:
        rgb = protocol["input_rgb"]
        options = rgb.setdefault("loader_options", {})
        options["depth_subdir"] = "depth"
        options.pop("depth_confidence_threshold", None)
        options["max_frames"] = view_count
        rgb.setdefault("environment", {}).update(
            FF_SCANNETPP_WHITELIST="1", FF_SCANNETPP_DEPTH_CONFIDENCE_THRESHOLD="")
        rgb["depth_contract"] = "pipeline GT/DA3 camera-Z depth in metres with validity; no Pi3 confidence"
    return protocol

