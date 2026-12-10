"""Run MIDI inside its own environment without changing the upstream sources."""
import argparse
import json
from pathlib import Path
import time


def run(job):
    import torch
    from midi.pipelines.pipeline_midi import MIDIPipeline
    from scripts.inference_midi import run_midi

    settings = job["settings"]
    input_dir = Path(job["input_dir"])
    native_dir = Path(job["native_dir"])
    native_dir.mkdir(parents=True)
    started = time.perf_counter()
    pipe = MIDIPipeline.from_pretrained(
        settings["weights"], local_files_only=True,
        torch_dtype=torch.bfloat16).to("cuda")
    pipe.init_custom_adapter(set_self_attn_module_names=[
        "blocks.8", "blocks.9", "blocks.10", "blocks.11", "blocks.12"])
    if settings["vae_slicing"]:
        pipe.enable_vae_slicing()
    scene = run_midi(
        pipe, rgb_image=str(input_dir / "rgb.png"),
        seg_image=str(input_dir / "instances.png"), seed=job["seed"],
        num_inference_steps=settings["num_inference_steps"],
        guidance_scale=settings["guidance_scale"],
        do_image_padding=settings["do_image_padding"])
    objects = []
    # Upstream run_midi constructs Scene(trimeshes) in sorted PNG label order.
    for index, mesh in enumerate(scene.geometry.values(), start=1):
        path = native_dir / f"object_{index:03d}.glb"
        mesh.export(path)
        objects.append(dict(native_object_id=index, mesh_path=str(path)))
    result = dict(objects=objects,
                  elapsed_seconds=time.perf_counter() - started,
                  peak_cuda_GiB=torch.cuda.max_memory_allocated() / 2**30)
    (native_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    run(json.loads(Path(args.job).read_text()))


if __name__ == "__main__":
    main()
