from __future__ import annotations

import gc
import hashlib
from importlib.util import find_spec
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .geometry import bbox_distances, read_json, seed_for, write_json


def _base_identity(root):
    root = Path(root)
    names = ("config.json", "decision_config.json", "MODEL_MANIFEST.json")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in names if (root / name).is_file()}


class D3Oracle:
    def __init__(self, checkpoint, device="cuda:0", batch_size=4):
        if find_spec("ft_d3_mini") is None:
            sys.path.append(str(Path(__file__).resolve().parents[2] / "backup"))

        import torch
        from ft_d3_mini.config import Config, Paths, Data, Model, Train
        from ft_d3_mini.model import D3DecisionModel, DecisionCollator

        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False, mmap=True
        )
        self.config = Config()
        for name, cls in [
            ("paths", Paths),
            ("data", Data),
            ("model", Model),
            ("train", Train),
        ]:
            setattr(self.config, name, cls(**payload["config"][name]))
        if payload["base_identity"] != _base_identity(self.config.paths.model):
            raise ValueError("Frozen d3 base checkpoint identity differs from training")
        self.device = torch.device(device)
        self.model = D3DecisionModel.from_config(self.config, self.device)
        self.model.load_trainable_state(payload["trainable"])
        self.model.eval()
        self.model.requires_grad_(False)
        self.collator = DecisionCollator(
            self.config.paths.model, self.config.model.max_input_tokens
        )
        self.batch_size = batch_size
        self.identity = dict(
            checkpoint=str(Path(checkpoint).resolve()),
            step=payload["step"],
            base_identity=payload["base_identity"],
            input="selected RGB + marked instance masks only",
        )
        del payload
        gc.collect()

    def predict(self, examples):
        import torch
        from ft_d3_mini.model import move_batch

        records = []
        for start in range(0, len(examples), self.batch_size):
            items = examples[start : start + self.batch_size]
            batch = self.collator(items)
            moved = move_batch(batch, self.device)
            # Placeholder labels are solely a collator requirement; never calculate loss.
            moved.pop("labels")
            moved.pop("tasks")
            with (
                torch.inference_mode(),
                torch.autocast(
                    self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ),
            ):
                output = self.model(**moved)
            for i, example in enumerate(items):
                keys = list(example.question["criteria"])
                probabilities = (
                    torch.softmax(output["logits"][i, : len(keys)].float(), -1)
                    .cpu()
                    .tolist()
                )
                records.append(
                    dict(
                        prediction=keys[int(np.argmax(probabilities))],
                        probabilities=dict(zip(keys, probabilities)),
                        input_tokens=int(batch["lengths"][i]),
                        question=example.question,
                        state=example.state,
                        metadata=example.metadata,
                    )
                )
        return records


def input_frames(scene):
    result = []
    for f in scene.manifest["frames"]:
        index = int(f["view_index"])
        rgb = scene.directory / "selected_rgb" / f"view_{index:04d}.png"
        mask = scene.directory / "selected_masks" / f"view_{index:04d}.npy"
        if not rgb.exists() or not mask.exists():
            raise FileNotFoundError(f"Missing selected observation: {rgb}, {mask}")
        result.append((index, Image.open(rgb).convert("RGB"), np.load(mask)))
    return result


def make_example(scene, frames, red, blue, task, config, image_directory):
    from ft_d3_mini.questions import make_question
    from multi_view_trellisv2_common.instance_marking import mark_instances

    red_id = int(scene.records[red]["mask_id"])
    blue_id = int(scene.records[blue]["mask_id"]) if blue is not None else None
    images, views, paths = [], [], []
    tag = f"{task}_red{red_id:04d}" + (
        f"_blue{blue_id:04d}" if blue_id is not None else ""
    )
    for index, rgb, ids in frames:
        rm, bm = (
            ids == red_id,
            ids == blue_id if blue_id is not None else np.zeros_like(ids, dtype=bool),
        )
        if not rm.any() and not bm.any():
            continue
        marked = mark_instances(
            np.asarray(rgb),
            rm,
            bm,
            alpha=config.data.overlay_alpha,
            outline_width=config.data.outline_width,
            max_side=config.data.image_max_side,
        )
        images.append(marked)
        if image_directory is not None:
            path = image_directory / f"{tag}_view{index:04d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            marked.save(path, quality=90)
            paths.append(str(path))
        views.append(
            dict(view_index=index, red_pixels=int(rm.sum()), blue_pixels=int(bm.sum()))
        )
    if not images or not any(v["red_pixels"] for v in views):
        return None
    if blue is not None and not any(v["blue_pixels"] for v in views):
        return None
    state = dict(
        observations="Different camera views of one static room. Red translucent fill and contour identify the target instance.",
        markers={"red": "the target object"},
        number_of_images=len(images),
    )
    if blue is not None:
        state["markers"]["blue"] = "the reference object"
        state["observations"] += (
            " Blue fill and contour identify one other instance; colors keep the same identity across all views."
        )
    question = make_question(
        task, np.random.default_rng(seed_for(scene.scene_id + tag))
    )
    return SimpleNamespace(
        task=task,
        state=state,
        question=question,
        label=next(iter(question["criteria"])),
        images=images,
        metadata=dict(
            red_mask_id=red_id,
            blue_mask_id=blue_id,
            input_views=views,
            marked_images=paths,
        ),
    )


def would_cycle(nodes, child, parent):
    seen = {child}
    while isinstance(parent, int):
        if parent in seen:
            return True
        seen.add(parent)
        parent = nodes[parent].get("parent")
    return False


def infer_forest(
    scene,
    oracle,
    destination,
    *,
    parent_threshold=0.55,
    pair_threshold=0.60,
    distance="signed_min",
    save_images=True,
    seed_forest=None,
):
    """One parent query per instance; adaptive nearest-first pair queries, no forced parent."""
    destination = Path(destination)
    output = destination / "relations.json"
    if output.exists():
        old = read_json(output)
        if old["oracle"] == oracle.identity and old["distance"] == distance:
            return old
        raise ValueError(f"Relation cache configuration mismatch: {output}")
    started = time.perf_counter()
    frames = input_frames(scene)
    cached_roots = {
        n["mask_id"]: n["parent_prediction"]
        for n in (seed_forest or {}).get("nodes", [])
        if "parent_prediction" in n
    }
    cached_pairs = {
        (q["metadata"]["red_mask_id"], q["metadata"]["blue_mask_id"]): {
            k: q[k]
            for k in [
                "prediction",
                "probabilities",
                "input_tokens",
                "question",
                "state",
                "metadata",
            ]
        }
        for q in (seed_forest or {}).get("queries", [])
        if q.get("task") == "pair" and "probabilities" in q
    }
    nodes, examples, mapping, audit = [], [], [], []
    root_rows = {}
    for i, record in enumerate(scene.records):
        node = dict(
            index=i,
            mask_id=int(record["mask_id"]),
            object_id=record["object_id"],
            parent="unresolved",
            relation="unresolved",
            confidence=0.0,
            status="unobserved",
        )
        nodes.append(node)
        if node["mask_id"] in cached_roots:
            root_rows[i] = cached_roots[node["mask_id"]]
            continue
        ex = make_example(
            scene,
            frames,
            i,
            None,
            "parent",
            oracle.config,
            destination / "query_images" if save_images else None,
        )
        if ex is not None:
            examples.append(ex)
            mapping.append(i)
    root_rows.update(zip(mapping, oracle.predict(examples)))
    mapping = sorted(root_rows)
    for i, row in sorted(root_rows.items()):
        nodes[i].update(parent_prediction=row, status="ambiguous")
        kind = row["prediction"]
        confidence = row["probabilities"][kind]
        audit.append(dict(task="parent", child=i, **row))
        if kind != "other_object" and confidence >= parent_threshold:
            nodes[i].update(
                parent=kind,
                relation=f"attached_{kind}",
                confidence=confidence,
                status="accepted",
            )
    queues = {}
    for i in mapping:
        prediction = nodes[i]["parent_prediction"]
        if prediction["prediction"] != "other_object":
            continue
        candidates = []
        for j in range(len(nodes)):
            if i == j:
                continue
            signed, separated = bbox_distances(
                scene.meshes[i].bounds, scene.meshes[j].bounds
            )
            candidates.append(dict(index=j, signed_min=signed, euclidean=separated))
        # Equal signed distances resolved by actual separation and ID, reproducibly.
        queues[i] = sorted(
            candidates,
            key=lambda q: (
                q["signed_min" if distance == "signed_min" else "euclidean"],
                q["euclidean"],
                nodes[q["index"]]["mask_id"],
            ),
        )
        nodes[i]["candidate_order"] = queues[i].copy()
    # Process one candidate per unresolved child per round, batching independent queries.
    while any(queues.values()):
        examples, batch, reused = [], [], []
        for i in sorted(queues):
            if nodes[i]["status"] == "accepted" or not queues[i]:
                continue
            candidate = queues[i].pop(0)
            j = candidate["index"]
            pair_key = (nodes[i]["mask_id"], nodes[j]["mask_id"])
            # This candidate cannot pass the existing acceptance rule under any
            # model answer, so avoid an unnecessary multimodal forward pass.
            if candidate["euclidean"] > 0.35 * scene.length:
                audit.append(
                    dict(
                        task="pair",
                        child=i,
                        candidate=j,
                        distance=candidate,
                        rejected="geometrically_remote",
                    )
                )
                continue
            if pair_key in cached_pairs:
                reused.append(((i, j, candidate), cached_pairs[pair_key]))
                continue
            ex = make_example(
                scene,
                frames,
                i,
                j,
                "pair",
                oracle.config,
                destination / "query_images" if save_images else None,
            )
            if ex is None:
                audit.append(
                    dict(
                        task="pair",
                        child=i,
                        candidate=j,
                        rejected="reference_not_visible",
                    )
                )
                continue
            examples.append(ex)
            batch.append((i, j, candidate))
        for (i, j, candidate), row in [*reused, *zip(batch, oracle.predict(examples))]:
            kind = row["prediction"]
            confidence = row["probabilities"][kind]
            decision = dict(
                task="pair", child=i, candidate=j, distance=candidate, **row
            )
            # Reverse-direction supports/contains never become a child->parent edge.
            if kind not in {"on_surface", "inside"}:
                decision["rejected"] = "not_child_to_parent"
            elif confidence < pair_threshold:
                decision["rejected"] = "low_confidence"
            elif would_cycle(nodes, i, j):
                decision["rejected"] = "cycle"
            elif candidate["euclidean"] > 0.35 * scene.length:
                decision["rejected"] = "geometrically_remote"
            else:
                root_confidence = nodes[i]["parent_prediction"]["probabilities"][
                    "other_object"
                ]
                nodes[i].update(
                    parent=j,
                    relation=kind,
                    confidence=min(confidence, root_confidence),
                    status="accepted",
                    pair_prediction=row,
                )
                queues[i] = []
                decision["accepted"] = True
            audit.append(decision)
    for n in nodes:
        if n["status"] != "accepted" and "candidate_order" in n:
            n["status"] = "exhausted_candidates"
    result = dict(
        schema_version=1,
        scene_id=scene.scene_id,
        oracle=oracle.identity,
        distance=distance,
        distance_definition="min(max(Amin-Bmax, Bmin-Amax)); negative overlap retained"
        if distance == "signed_min"
        else "Euclidean AABB separation",
        thresholds=dict(parent=parent_threshold, pair=pair_threshold),
        nodes=nodes,
        queries=audit,
        query_count=len([q for q in audit if "probabilities" in q]),
        elapsed_seconds=time.perf_counter() - started,
        unresolved_count=sum(n["parent"] == "unresolved" for n in nodes),
        note="Unresolved roots are explicit abstentions; no synthetic floor parent or forced positive pair.",
    )
    write_json(output, result)
    return result
