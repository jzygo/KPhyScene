"""Train the PAT decoder with a frozen v3 or PartField encoder."""

import argparse
import datetime
import json
import logging
import math
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import broadcast_object_list, set_seed
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joint_decoder import DEFAULT_CONFIG
from joint_decoder.particulate import datasets, models
from joint_decoder.particulate.pat_graph import graph_config
from joint_decoder.particulate.v3_encoder import NewParticulate, encoder_config, load_encoder_checkpoint


logger = get_logger(__name__)


def create_dataset(config: Dict[str, Any], split: str) -> datasets.OntheFlyArticulated3DDataset:
    """Build one dataset while applying its optional train/test split file."""
    cached_files = None
    split_file = config.get("data_split_file")
    if split_file:
        split_data = OmegaConf.load(split_file)
        cached_files = list(split_data[split])

    dataset_type = config.get("dataset_type", "OntheFlyArticulated3DDataset")
    constructors = {
        "OntheFlyArticulated3DDataset": datasets.OntheFlyArticulated3DDataset,
        "UnifiedArticulationDataset": datasets.UnifiedArticulationDataset,
    }
    if dataset_type not in constructors:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    extra = {}
    if dataset_type == "UnifiedArticulationDataset":
        extra = dict(
            sources=config.get("sources"), split=split,
            validation_fraction=config.get("validation_fraction", 0.1),
            split_seed=config.get("split_seed", 93),
            num_cached_points=config.get("num_cached_points", 40000),
            balanced_source_motion=config.get("balanced_source_motion", True) and split == "train",
            motion_probabilities=config.get("motion_probabilities", [0.15, 0.15, 0.7]),
            v3_config=config.get("v3_config"),
            pat_graph_config=config.get("pat_graph_config"),
        )
    return constructors[dataset_type](
        root=config["root"],
        feat_root=config.get("feat_root"),
        num_points=config["num_points"],
        num_poses=config.get("num_poses", 12),
        include_point_prompts=False,
        include_text_labels=False,
        sharp_point_ratio=config.get("sharp_point_ratio", 0.5),
        resting_state_prob=config.get("resting_state_prob", 0.25),
        max_parts=config.get("max_parts", 16),
        cached_files=cached_files,
        use_augmentation=config.get("use_augmentation", False) and split == "train",
        normalize_points=config.get("normalize_points", True),
        compute_feat_on_the_fly=config.get("compute_feat_on_the_fly", True),
        normal_dropout_rate=config.get("normal_dropout_rate", 0.0),
        random_scale=config.get("random_scale", [1.0, 1.0]),
        random_translation_std=config.get("random_translation_std", 0.0),
        random_rotation_deg_std=config.get("random_rotation_deg_std", 0.0),
        **extra,
    )


def build_model(config: DictConfig, *, initialize: Optional[bool] = None) -> torch.nn.Module:
    if initialize is None:
        initialize = not bool(config.get("resume_from_checkpoint"))
    encoder_type = config.get("encoder_type", "v3")
    if encoder_type not in {"v3", "partfield"}:
        raise ValueError(f"Unknown encoder_type: {encoder_type}")
    constructors = {"S": models.PAT_S, "B": models.PAT_B, "L": models.PAT_L, "XL": models.PAT_XL}
    try:
        constructor = constructors[config.model_type]
    except KeyError as error:
        raise ValueError(f"Unknown model type: {config.model_type}") from error
    model = constructor(
        input_dim=config.model_input_dim,
        dropout=config.model_dropout,
        use_normals=config.model_use_normals,
        max_parts=config.model_max_parts,
        use_part_id_embedding=config.model_use_part_id_embedding,
        use_raw_coords=config.model_use_raw_coords,
        use_point_features_for_motion_decoding=config.model_use_point_features_for_motion_decoding,
        num_mask_hypotheses=config.model_num_mask_hypotheses,
        motion_representation=config.model_motion_representation,
    )
    if initialize:
        state = torch.load(config.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
    graph = graph_config(config.get("pat_graph"))
    if graph:
        config.pat_graph = graph
    if encoder_type == "partfield":
        from joint_decoder.particulate.partfield_encoder import PartFieldParticulate

        return PartFieldParticulate(model, pretrained=initialize, pat_graph_config=graph)

    payload = None
    if initialize:
        payload = load_encoder_checkpoint(config.encoder_checkpoint)
    if not config.get("encoder_config"):
        if payload is None:
            payload = load_encoder_checkpoint(config.encoder_checkpoint)
        config.encoder_config = payload["config"]
    if config.get("encoder_model_overrides"):
        config.encoder_config = OmegaConf.merge(
            config.encoder_config, {"model": config.encoder_model_overrides})
    v3_config = encoder_config(OmegaConf.to_container(config.encoder_config, resolve=True))
    return NewParticulate(model, v3_config, payload["model"] if initialize else None,
                          pat_graph_config=graph)


def weighted_loss(losses: Dict[str, torch.Tensor], config: DictConfig) -> torch.Tensor:
    weights = {
        "point_mask_loss": config.loss_weight_point_mask,
        "dice_loss": config.loss_weight_dice,
        "motion_hierarchy_loss": config.loss_weight_motion_hierarchy,
        "part_motion_classification_loss": config.loss_weight_part_motion_classification,
        "part_motion_axis_loss_revolute": config.loss_weight_part_motion_axis_revolute,
        "part_motion_axis_loss_prismatic": config.loss_weight_part_motion_axis_prismatic,
        "part_motion_range_loss_revolute": config.loss_weight_part_motion_range_revolute,
        "part_motion_range_loss_prismatic": config.loss_weight_part_motion_range_prismatic,
        "point_closest_point_on_axis_loss": config.loss_weight_point_closest_point_on_axis,
    }
    return sum(weights[name] * value for name, value in losses.items())


def save_checkpoint(accelerator: Accelerator, model: torch.nn.Module, run_dir: Path, step: Optional[int]) -> None:
    name = "final_model" if step is None else f"checkpoint-{step:07d}"
    output = run_dir / name
    accelerator.save_state(output)
    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(model).state_dict(), output / "model.pt")


def train(config: DictConfig, *, run_dir: Optional[Path] = None) -> None:
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with=None if config.logger_type == "none" else config.logger_type,
        project_dir=config.output_dir,
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    set_seed(config.seed, device_specific=True)
    encoder_type = config.get("encoder_type", "v3")
    graph = graph_config(config.get("pat_graph"))
    if config.get("resume_from_checkpoint"):
        previous_path = Path(config.resume_from_checkpoint).parent / "config.yaml"
        if previous_path.exists():
            previous = OmegaConf.load(previous_path)
            if previous.get("encoder_type", "v3") != encoder_type:
                raise ValueError("Cannot change encoder_type when resuming a complete checkpoint")
            if bool(graph_config(previous.get("pat_graph"))) != bool(graph):
                raise ValueError("Cannot change pat_graph.enabled when resuming a complete checkpoint")

    # Resolve the checkpoint geometry before creating datasets or saving config.
    model = build_model(config, initialize=not bool(config.get("resume_from_checkpoint")))
    if (encoder_type == "v3" or graph) and config.dataset_args.dataset_type != "UnifiedArticulationDataset":
        raise ValueError("The v3 encoder and PAT graph require UnifiedArticulationDataset surface meshes")
    if not config.dataset_args.compute_feat_on_the_fly:
        raise ValueError(f"encoder_type={encoder_type} requires compute_feat_on_the_fly=true")

    supplied_run_dir = run_dir is not None
    if run_dir is None:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S") if accelerator.is_main_process else None
        timestamp = broadcast_object_list([timestamp], from_process=0)[0]
        run_dir = Path(config.output_dir) / f"{config.exp_name}-{config.model_type}_{timestamp}"
    if accelerator.is_main_process:
        # The launcher pre-creates its directory to capture startup output.
        run_dir.mkdir(parents=True, exist_ok=supplied_run_dir)
        OmegaConf.save(config, run_dir / "config.yaml")
    accelerator.wait_for_everyone()

    shared = OmegaConf.to_container(config.dataset_args, resolve=True)
    input_keys = ["all_points"] if encoder_type == "partfield" else ["v3_geometry"]
    if encoder_type == "v3":
        shared["v3_config"] = OmegaConf.to_container(config.encoder_config, resolve=True)
    if graph:
        shared["pat_graph_config"] = graph
        input_keys.append("pat_graph_geometry")
    dataset_configs = []
    for item in shared.pop("datasets"):
        dataset_configs.append({**shared, **item})
    train_sets = [create_dataset(item, "train") for item in dataset_configs]
    if not train_sets or any(len(dataset) == 0 for dataset in train_sets):
        raise ValueError("Each configured training dataset must contain at least one eligible object")
    train_dataset = ConcatDataset(train_sets)
    logger.info("Training on %d processes; dataset objects=%s; run_dir=%s",
                accelerator.num_processes, [len(dataset) for dataset in train_sets], run_dir)
    summaries = [getattr(dataset, "inventory_summary", dict(objects=len(dataset))) for dataset in train_sets]
    if accelerator.is_main_process:
        (run_dir / "data_sampling.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
        logger.info("Data sampling: %s", json.dumps(summaries, ensure_ascii=False))
    sampler = datasets.WeightedConcatSampler(
        [len(dataset) for dataset in train_sets],
        [item.get("sampling_rate", 1.0) for item in dataset_configs],
        num_samples=config.samples_per_epoch,
        seed=config.seed,
        sample_weights=[getattr(dataset, "sampling_weights", None) for dataset in train_sets],
    )
    mixed_sampler = None
    loader_options = dict(num_workers=config.num_workers, pin_memory=True,
        persistent_workers=config.num_workers > 0,
        collate_fn=train_sets[0].get_collate_fn(config.model_max_parts))
    if graph:
        from joint_decoder.particulate.pat_graph.sampling import MixedPointBatchSampler, PointCountDataset
        # NCCL/OpenMP are initialized before workers start. Forking that state
        # can segfault/deadlock; persistent spawned workers amortize startup.
        loader_options['collate_fn'] = partial(datasets.collate_fn, max_parts=config.model_max_parts)
        if config.num_workers > 0:
            loader_options['multiprocessing_context'] = 'spawn'
        mixed_sampler = MixedPointBatchSampler(sampler, config.batch_size, accelerator.num_processes, config.seed)
        accelerator.register_for_checkpointing(mixed_sampler)
        loader = DataLoader(PointCountDataset(train_sets), batch_sampler=mixed_sampler, **loader_options)
    else:
        loader = DataLoader(train_dataset, batch_size=config.batch_size,
                            sampler=sampler, drop_last=True, **loader_options)

    if config.get("init_checkpoint") and not config.get("resume_from_checkpoint"):
        logger.info("Strictly loaded PAT decoder: %s", config.init_checkpoint)
        if encoder_type == "v3":
            logger.info("Strictly loaded v3 encoder: %s", config.encoder_checkpoint)
    learning_rate = config.learning_rate
    if config.scale_lr:
        learning_rate *= accelerator.num_processes * config.gradient_accumulation_steps * config.batch_size
    logger.info("Batch per GPU=%d; accumulation=%d; global batch=%d; learning rate=%g",
                config.batch_size, config.gradient_accumulation_steps,
                accelerator.num_processes * config.gradient_accumulation_steps * config.batch_size,
                learning_rate)
    if graph:
        logger.info('PAT graph enabled after blocks 2,4: %d anchors; 75%% 2048 / 25%% 4096 points; persistent spawn workers',
                    graph['num_anchors'])
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.adam_weight_decay, eps=config.adam_epsilon,
    )
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, config.lr_warmup_steps * accelerator.num_processes,
        config.max_train_steps * accelerator.num_processes, min_lr_rate=0.1,
    )
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    if encoder_type == "partfield":
        logger.info("Frozen PartField encoder with %d-dimensional features and PAT decoder are ready; starting training",
                    config.model_input_dim)
    else:
        adapter = accelerator.unwrap_model(model).feature_adapter[1]
        logger.info("Frozen v3 encoder with embedding head, %d -> %d feature adapter and PAT decoder are ready; starting training",
                    adapter.in_features, adapter.out_features)

    if config.logger_type != "none":
        accelerator.init_trackers("particulate", config=OmegaConf.to_container(config, resolve=True), init_kwargs={"wandb": {"name": config.exp_name}})

    step = 0
    if config.resume_from_checkpoint:
        accelerator.load_state(config.resume_from_checkpoint)
        step = int(Path(config.resume_from_checkpoint).name.rsplit("-", 1)[-1])
        # Accelerate advances the scheduler once per rank at each update.
        # Rebase its counter when resuming with a different number of GPUs.
        scheduler.scheduler.last_epoch = step * accelerator.num_processes
        logger.info("Resumed training from step %d: %s", step, config.resume_from_checkpoint)
    progress = tqdm(total=config.max_train_steps, initial=step, disable=not accelerator.is_local_main_process)
    epoch = 0
    while step < config.max_train_steps:
        if mixed_sampler is None:
            sampler.set_epoch(epoch)
            epoch += 1
        else:
            epoch = mixed_sampler.epoch+1
            loader.set_epoch(mixed_sampler.epoch)
        for batch in loader:
            with accelerator.accumulate(model):
                losses, _ = model(
                    xyz=batch["xyz"], normals=batch.get("normals"),
                    part_ids=batch["part_ids"], num_valid_parts=batch["num_valid_parts"],
                    part_structure_matrix=batch["part_structure_matrix"],
                    gt_part_motion_class=batch["gt_part_motion_class"],
                    gt_revolute_plucker=batch["gt_revolute_plucker"],
                    gt_revolute_range=batch["gt_revolute_range"],
                    gt_prismatic_axis=batch["gt_prismatic_axis"],
                    gt_prismatic_range=batch["gt_prismatic_range"],
                    gt_closest_point_on_axis=batch["gt_closest_point_on_axis"],
                    run_matching=True,
                    **{key: batch[key] for key in input_keys},
                )
                loss = weighted_loss(losses, config)
                if not torch.isfinite(loss.detach()):
                    raise FloatingPointError(f"Nonfinite loss on rank {accelerator.process_index}: {losses}")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if mixed_sampler is not None:
                mixed_sampler.advance()
            if accelerator.sync_gradients:
                step += 1
                progress.update(1)
                if step <= 2 or step % config.log_interval == 0:
                    metrics = {name: accelerator.gather(value.detach()).mean().item() for name, value in losses.items()}
                    metrics.update(loss=accelerator.gather(loss.detach()).mean().item(), lr=scheduler.get_last_lr()[0])
                    if graph:
                        metrics['num_points'] = batch['xyz'].shape[1]
                    accelerator.log(metrics, step=step)
                    progress.set_postfix(loss=f"{metrics['loss']:.4f}")
                    if accelerator.is_main_process:
                        with (run_dir / "metrics.jsonl").open("a") as stream:
                            stream.write(json.dumps(dict(step=step, epoch=epoch, **metrics)) + "\n")
                        logger.info("step=%d loss=%.6f lr=%g", step, metrics["loss"], metrics["lr"])
                if step % config.ckpt_interval == 0:
                    save_checkpoint(accelerator, model, run_dir, step)
                if step >= config.max_train_steps:
                    break
        if mixed_sampler is not None and step < config.max_train_steps:
            mixed_sampler.next_epoch()
    accelerator.wait_for_everyone()
    save_checkpoint(accelerator, model, run_dir, None)
    if graph and config.num_workers > 0:
        # We normally stop at max_train_steps in the middle of an epoch. Join
        # persistent workers while Torch/NCCL and shared-memory queues are still
        # alive, rather than terminating their native work at interpreter exit.
        from joint_decoder.particulate.pat_graph.sampling import shutdown_loader
        shutdown_loader(loader)
    accelerator.end_training()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-dir", type=Path, help="Use a directory reserved by the launcher")
    args = parser.parse_args()
    train(OmegaConf.load(args.config), run_dir=args.run_dir)


if __name__ == "__main__":
    main()
