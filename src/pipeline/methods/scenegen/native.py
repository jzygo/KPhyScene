"""Run SceneGen's official single- or multi-image conditioning and layout."""
import argparse
import json
from pathlib import Path

from PIL import Image
import trimesh

from pipeline.runtime.native import install_local_dinov2


def load_prompts(input_dir, matching):
    """Use one object permutation across views, then restore the shared identity order."""
    objects = matching["matches"]
    views = [input_dir / view for view in matching["views"]]
    order = sorted(range(len(objects)), key=lambda i: sum(objects[i]["mask_pixel_counts"]), reverse=True)
    restore = sorted(range(len(order)), key=lambda i: order[i])
    ordered = [objects[i] for i in order]

    def read(path):
        with Image.open(path) as image:
            return image.copy()

    images, masks, scenes = [], [], []
    for index, directory in enumerate(views):
        images.append([read(views[obj["appearance_view_indices"][index]] /
                            f"{obj['native_object_id']:04d}.png") for obj in ordered])
        masks.append([read(directory / f"{obj['native_object_id']:04d}_mask.png") for obj in ordered])
        scenes.append(read(directory / "scene.png"))
    # Official run_scene dispatches on flat [object] versus nested [view][object].
    prompts = dict(image=images, mask_image=masks, scene_image=scenes)
    if len(views) == 1:
        prompts = {key: value[0] for key, value in prompts.items()}
    return prompts, order, restore


def run(job):
    from scenegen.pipelines import SceneGenImageToScenePipeline

    input_dir, native_dir = Path(job["input_dir"]), Path(job["native_dir"])
    settings = job["settings"]
    matching = json.loads((input_dir / "matching.json").read_text())
    objects = matching["matches"]
    prompts, order, restore = load_prompts(input_dir, matching)
    install_local_dinov2(SceneGenImageToScenePipeline, settings["dino_source"], settings["dino_checkpoint"])
    pipeline = SceneGenImageToScenePipeline.from_pretrained(settings["checkpoint"])
    pipeline.cuda()
    outputs = pipeline.run_scene(
        **prompts, seed=job["seed"],
        preprocess_image=True,
        sparse_structure_sampler_params=settings["sparse_structure_sampler_params"],
        slat_sampler_params=settings["slat_sampler_params"],
        resorted_indices=restore,
    )
    scene = outputs["scene"]
    native_dir.mkdir(parents=True)
    # run_scene adds its assets in restored input order. Preserve each node's
    # complete layout and normalization transform when exporting it separately.
    records = []
    for obj, node in zip(objects, scene.graph.nodes_geometry):
        transform, geometry_name = scene.graph[node]
        asset = trimesh.Scene()
        asset.add_geometry(scene.geometry[geometry_name], transform=transform)
        path = native_dir / f"{obj['native_object_id']:04d}.glb"
        asset.export(path)
        records.append(dict(native_object_id=obj["native_object_id"], mesh_path=str(path)))
    result = dict(objects=records, view_count=matching["view_count"],
                  query_native_object_id=objects[order[0]]["native_object_id"],
                  anchor_native_object_id=objects[0]["native_object_id"],
                  inference_order=[objects[i]["native_object_id"] for i in order],
                  material_decoded=False, layout_source="scenegen_first_restored_asset",
                  scene_normalization="official_run_scene")
    (native_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    run(json.loads(Path(args.job).read_text()))


if __name__ == "__main__":
    main()
