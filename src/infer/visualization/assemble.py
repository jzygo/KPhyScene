"""Compose shared-camera reconstructions and optional motion comparisons."""

from pathlib import Path

from PIL import Image, ImageDraw


def panels(images, title, labels):
    width, height = images[0].size
    frame = Image.new("RGB", (len(images) * width, height + 50), "#181c23")
    draw = ImageDraw.Draw(frame)
    draw.text((8, 5), title, fill="white")
    for index, (image, label) in enumerate(zip(images, labels)):
        frame.paste(image, (index * width, 50))
        draw.text((index * width + 8, 28), label, fill="white")
    return frame


def assemble(scene_dir, request, reconstruction):
    scene_dir = Path(scene_dir)
    root = Path(request["frames"])
    outputs = []
    rgbs = {
        int(row["view_index"]): row["selected_rgb"]
        for row in reconstruction["selected_rgb"]
    }
    unknown = len(request["unknown_gt"])
    geometry = "Reconstructed" if request["no_mat"] else "Reconstructed PBR"
    placement = "optimized placement" if request["physics_optimized"] else "original placement"
    for view in request["views"]:
        name = view["name"]
        def rendered(variant, index):
            with Image.open(root / name / variant / f"{index:04d}.png") as image:
                return image.convert("RGB")

        for key in request["motion_variants"]:
            frames = []
            for index in range(request["motion_frames"]):
                images, labels = [], []
                if "gt" in request["variants"]:
                    images.extend((rendered("gt", index), rendered(f"gt_decoded_{key}", index)))
                    labels.extend((f"GT motion (unknown annotations: {unknown})", f"GT mesh + {key}"))
                images.append(rendered(key, index))
                labels.append(f"Inferred motion: {key} | {placement}")
                frames.append(panels(images, f"{request['scene_id']} | {name} | t={index / 10:.1f}s", labels))
            path = scene_dir / f"{name}_motion_{key}.gif"
            tmp = path.with_suffix(".gif.tmp")
            frames[0].save(
                tmp,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=100,
                loop=0,
                optimize=False,
            )
            tmp.replace(path)
            outputs.append(path.name)
        images, labels = [], []
        if name.startswith("view_"):
            index = int(name.split("_")[1])
            with Image.open(rgbs[index]) as image:
                left = image.convert("RGB").resize(
                    (view["width"], view["height"]), Image.Resampling.LANCZOS
                )
            images.append(left)
            labels.append("Input RGB")
        images.append(rendered(request["prediction_variant"], 0))
        labels.append(f"{geometry} | {placement}")
        result = panels(images, f"{request['scene_id']} | {name}", labels)
        path = scene_dir / (f"{name}_gt_render.png" if name.startswith("view_") else "overview_render.png")
        result.save(path)
        outputs.append(path.name)
    return outputs
