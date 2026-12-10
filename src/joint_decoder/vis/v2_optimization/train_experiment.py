#!/usr/bin/env python3
"""Controlled short-run adaptation of an immutable v2 checkpoint."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.environ.setdefault('MKL_NUM_THREADS', '8')
PROJECT = Path('/home/jizy/project/phys_world/project/src')
sys.path.insert(0, str(PROJECT))
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from architecture import configure_model, get_experiment_config
from evaluate import evaluate
from part_losses import part_loss
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.config import load_config
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.model import PartAutoEncoder


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def read_config(values):
    config = load_config()
    for section, options in values.items():
        for key, value in options.items():
            setattr(getattr(config, section), key, value)
    return config.validate()


def load_model(base, variant='baseline', adapter=None, device='cuda'):
    payload = torch.load(base, map_location='cpu', mmap=True, weights_only=False)
    assert payload['contract'] == 'unified_vecset_part_embedding_v2'
    config = read_config(payload['config'])
    model = PartAutoEncoder(config.model, config.data.num_points).to(device)
    model.load_state_dict(payload['model'], strict=True)
    configure_model(model, variant)
    model.gradient_checkpointing = False
    if adapter is not None:
        adapted = torch.load(adapter, map_location='cpu', weights_only=False)
        assert adapted['variant'] == variant
        state = model.state_dict()
        for name, value in adapted['trainable_state'].items():
            assert name in state and state[name].shape == value.shape
            state[name] = value
        model.load_state_dict(state, strict=True)
    return model, config


class CachedObjects:
    def __init__(self, paths, seed, limit=64):
        self.paths, self.seed, self.limit = list(map(Path, paths)), seed, limit
        self.cache = OrderedDict()

    def get(self, index, step, micro, augment=True):
        path = self.paths[index]
        if path not in self.cache:
            with np.load(path) as data:
                points = data['points'].astype(np.float32)
                labels = data['labels'].astype(np.int64)
                vertices = data['norm_vertices'].astype(np.float32)
                metadata = json.loads(str(data['metadata'].item()))
            self.cache[path] = points, labels, vertices, metadata
            if len(self.cache) > self.limit:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        points, labels, vertices, metadata = self.cache[path]
        if augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, micro, 271]))
            rotation = Rotation.random(random_state=rng).as_matrix()
            rotated_vertices = vertices @ rotation.T
            center = (rotated_vertices.min(0) + rotated_vertices.max(0)) * .5
            radius = np.linalg.norm(rotated_vertices - center, axis=1).max()
            points = ((points @ rotation.T - center) / radius).astype(np.float32)
        return points, labels, metadata


def set_trainable(model, unfreeze_last=0, mode='head'):
    for name, parameter in model.named_parameters():
        enabled = name.startswith(('part_decoder_cross_attn.', 'part_to_outputs.', 'experiment_'))
        if mode == 'adapters':
            enabled = name.startswith('experiment_')
        elif mode == 'all':
            enabled = not name.startswith(('decoder_cross_attn.', 'to_outputs.'))
        if unfreeze_last:
            enabled |= any(name.startswith(f'layers.{i}.') for i in range(len(model.layers) - unfreeze_last, len(model.layers)))
        parameter.requires_grad_(enabled)


def save_adapter(path, model, config, optimizer, args, step, metrics):
    state = {name: value.detach().cpu().clone() for name, value in model.named_parameters()
             if value.requires_grad}
    payload = dict(contract='v2_part_optimization_adapter_v1', variant=args.variant,
                   experiment_config=get_experiment_config(model), config=asdict(config),
                   base_checkpoint=str(args.base_checkpoint), loss_mode=args.loss,
                   step=step, trainable_state=state,
                   optimizer=optimizer.state_dict() if args.train_mode != 'all' else None,
                   arguments=vars(args), metrics=metrics)
    temporary = Path(str(path) + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-checkpoint', type=Path, default=Path('/data/jizy/phys_world_outputs/point_part_segmentationv2/checkpoint_00011000.pt'))
    parser.add_argument('--data', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_optimization/data/manifest.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=['baseline', 'skip', 'local', 'wide'], default='baseline')
    parser.add_argument('--loss', choices=['baseline', 'contrast', 'hinge', 'prototype'], default='baseline')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gate-lr', type=float, default=1e-2)
    parser.add_argument('--backbone-lr', type=float, default=3e-6)
    parser.add_argument('--unfreeze-last', type=int, default=0)
    parser.add_argument('--train-mode', choices=['head', 'adapters', 'all'], default='head')
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--eval-at', type=int, nargs='*')
    parser.add_argument('--eval-first', action='store_true')
    parser.add_argument('--eval-only', choices=['tune', 'confirm', 'diagnostic32'])
    parser.add_argument('--seed', type=int, default=173)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--no-rotation', action='store_true')
    parser.add_argument('--temperature', type=float, default=.1)
    parser.add_argument('--contrast-scale', type=float, default=1.)
    parser.add_argument('--hinge-margin', type=float, default=.2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    manifest = json.loads(args.data.read_text())
    model, config = load_model(args.base_checkpoint, args.variant, args.resume)
    set_trainable(model, args.unfreeze_last, args.train_mode)
    model.gradient_checkpointing = args.train_mode == 'all'
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError('No trainable parameters in the requested mode')
    if args.eval_only:
        evaluate(model, manifest[args.eval_only], 'cuda', args.output / args.eval_only,
                 save_embeddings=True, tag=f'{args.variant}_{args.loss}')
        return
    groups = []
    for kind, lr in [('gate', args.gate_lr), ('head', args.lr), ('backbone', args.backbone_lr)]:
        parameters = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            actual = 'gate' if name.endswith('_gate') else ('head' if name.startswith(('part_', 'experiment_')) else 'backbone')
            if actual == kind:
                parameters.append(p)
        if parameters:
            groups.append(dict(params=parameters, lr=lr, initial_lr=lr,
                               weight_decay=0 if kind == 'gate' else .01, kind=kind))
    optimizer = torch.optim.AdamW(groups)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    run = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               trainable_parameters=trainable, experiment=get_experiment_config(model),
               original_backbone_frozen=args.unfreeze_last == 0 and args.train_mode != 'all',
               objective='single part objective; SDF output head not optimized',
               data_manifest_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
               gpu=torch.cuda.get_device_name(0), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
               optimizer_groups=[{k: v for k, v in g.items() if k != 'params'} for g in groups])
    write_json(args.output / 'run_config.json', run)
    if args.eval_first:
        evaluate(model, manifest['tune'], 'cuda', args.output / 'eval_0000', save_embeddings=True, tag='initial')
    dataset = CachedObjects(manifest['train'], args.seed)
    start_step = 0
    if args.resume:
        previous = torch.load(args.resume, map_location='cpu', weights_only=False)
        start_step = int(previous['step'])
        if (previous.get('optimizer') is not None
                and previous['arguments'].get('unfreeze_last', 0) == args.unfreeze_last
                and previous['arguments'].get('train_mode', 'head') == args.train_mode):
            optimizer.load_state_dict(previous['optimizer'])
    sequence = []
    epoch = 0
    while len(sequence) < (start_step + args.steps) * args.batch_size:
        order = np.random.default_rng(np.random.SeedSequence([args.seed, epoch])).permutation(len(dataset.paths))
        sequence.extend(order.tolist())
        epoch += 1
    best_score, best_step = -float('inf'), 0
    began = time.monotonic()
    for offset in range(1, args.steps + 1):
        step = start_step + offset
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scale = min(1., offset / 20)
        for group in optimizer.param_groups:
            kind = group['kind']
            group['lr'] = scale * {'gate': args.gate_lr, 'head': args.lr, 'backbone': args.backbone_lr}[kind]
        terms = []
        assets = []
        step_began = time.monotonic()
        for micro in range(args.batch_size):
            index = sequence[(step - 1) * args.batch_size + micro]
            points, labels, metadata = dataset.get(index, step, micro, not args.no_rotation)
            torch.manual_seed(args.seed + step * 17 + micro)
            batch = {'points': torch.as_tensor(points, device='cuda')}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embedding = model(batch)['part_embeddings']
            objective, metrics = part_loss(embedding, torch.as_tensor(labels, device='cuda'),
                args.loss, config.loss, seed=args.seed + step * 7919 + micro,
                temperature=args.temperature, scale=args.contrast_scale, margin=args.hinge_margin)
            if not torch.isfinite(objective):
                raise FloatingPointError(f'Nonfinite objective at step {step}')
            (objective / args.batch_size).backward()
            terms.append({'loss': float(objective.detach()), **{k: float(v) for k, v in metrics.items()}})
            assets.append(metadata['asset_id'])
            del embedding, objective, batch
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5., error_if_nonfinite=True)
        optimizer.step()
        gates = {name: float(p.detach()) for name, p in model.named_parameters() if name.endswith('_gate')}
        record = dict(step=step, elapsed_seconds=round(time.monotonic() - began, 3),
                      step_seconds=round(time.monotonic() - step_began, 3),
                      grad_norm=float(norm), assets=assets, gates=gates,
                      **{k: float(np.mean([t[k] for t in terms])) for k in terms[0]})
        with (args.output / 'training_log.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if offset == 1 or offset % 20 == 0:
            print(f'STEP {step} loss={record["loss"]:.4f} grad={record["grad_norm"]:.3f} '
                  f'seconds={record["step_seconds"]:.3f} gates={gates}', flush=True)
        should_evaluate = offset in args.eval_at if args.eval_at else offset % args.eval_every == 0
        if should_evaluate or offset == args.steps:
            report = evaluate(model, manifest['tune'], 'cuda', args.output / f'eval_{step:04d}',
                              save_embeddings=True, tag=f'{args.variant}_{args.loss}_{step}')
            metrics = report['summary']
            score = .5 * (metrics['ari'] + metrics['matched_part_miou'])
            save_adapter(args.output / 'last.pt', model, config, optimizer, args, step, metrics)
            if score > best_score:
                best_score, best_step = score, step
                save_adapter(args.output / 'best.pt', model, config, optimizer, args, step, metrics)
            write_json(args.output / 'best.json', dict(step=best_step, score=best_score, latest_step=step,
                                                      latest_metrics=metrics))
            print('EVAL', step, json.dumps(metrics), 'BEST', best_step, best_score, flush=True)
    print('DONE', args.output, 'best step', best_step, flush=True)


if __name__ == '__main__':
    main()
