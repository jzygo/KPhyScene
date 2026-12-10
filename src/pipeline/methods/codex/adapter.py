"""Shared observations → restricted Codex session → shared world-space scoring."""
from pipeline.contracts import Reconstruction
from pipeline.runtime.io import _json_dump

from .inputs import BACKGROUND_MASK_ID, prepare_bundle, audit_bundle
from .outputs import import_outputs
from .runtime import invoke_codex


def run(inputs, context):
    bundle = prepare_bundle(inputs, context.scene_dir)
    if context.config.codex.prepare_only:
        return None  # No source metadata, task files, matching, meshes or evaluation.
    with context.timer.measure("codex"):
        invocation = invoke_codex(context.config.codex, bundle)
    # The synchronous process and its final answer must be complete before even
    # the first identity-bearing output is imported or written.
    audit_bundle(bundle, after_inference=True)
    _json_dump(bundle.root / "codex_result.json", invocation)
    records, matching = import_outputs(inputs.source, bundle)
    _json_dump(bundle.root / "input_audit.json", dict(
        status="passed", observations_sha256=bundle.hashes,
        metadata_write_stage="after_codex_exit", background_mask_id=BACKGROUND_MASK_ID,
        boundary_filtered_mask_ids=list(bundle.boundary_ids)))
    return Reconstruction(
        records,
        dict(instance_source="gt", pose_source="codex_world_glb", background_mask_id=BACKGROUND_MASK_ID,
             codex_elapsed_seconds=invocation.get("elapsed_seconds"),
             codex_token_usage=invocation.get("token_usage"),
             selected_depth=[str(bundle.root / "selected_depth" / f"view_{i:04d}.npy")
                             for i in inputs.source.view_indices],
             selected_cameras=str(bundle.root / "cameras.json")),
        dict(codex_model=context.config.codex.model),
        dict(instance_matching=matching, glb_coordinate_system="world", codex_run_status=invocation["status"],
             inference_timing_scope="Shared depth preparation plus Codex subprocess wall time"))
