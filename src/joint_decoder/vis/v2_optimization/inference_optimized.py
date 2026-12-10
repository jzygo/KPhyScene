#!/usr/bin/env python3
"""Mesh-only inference from an original/full checkpoint or a base+adapter pair."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/jizy/project/phys_world/project/src')
sys.path[:0] = [str(HERE), str(PROJECT)]
import numpy as np
import torch

from architecture import configure_model, get_experiment_config
from multi_view_trellisv2_common.training_runtime import autocast_context
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation import CONTRACT
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.augmentation import normalize_mesh
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.config import load_config
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.model import PartAutoEncoder
from multi_view_trellisv2_stage2_joint_decoder.part_segmentation.sampling import sample_surface

ADAPTER_CONTRACT = 'v2_part_optimization_adapter_v1'
OPTIMIZED_CONTRACT = 'unified_vecset_part_embedding_v2_optimized'
PART_PREFIXES = ('part_decoder_cross_attn.', 'part_to_outputs.', 'experiment_')
SDF_SPECIFIC_PREFIXES = ('decoder_cross_attn.', 'to_outputs.')
_CPU_FPS_LOCK = threading.RLock()


def read_config(values):
    config = load_config()
    for section, options in values.items():
        if not hasattr(config, section):
            raise ValueError(f'unknown configuration section: {section}')
        for key, value in options.items():
            if not hasattr(getattr(config, section), key):
                raise ValueError(f'unknown configuration option: {section}.{key}')
            setattr(getattr(config, section), key, value)
    return config.validate()


def _read_checkpoint(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def _experiment(payload):
    config = payload.get('experiment_config', {'variant': payload.get('variant', 'baseline'), 'version': 1})
    variant = config.get('variant', payload.get('variant', 'baseline'))
    if payload.get('variant', variant) != variant or config.get('version', 1) != 1:
        raise ValueError('inconsistent variant or unsupported experiment version')
    if variant == 'local' and (config.get('neighbors', 16), config.get('feature_dim', 128)) != (16, 128):
        raise ValueError('this implementation requires local neighbors=16 and feature_dim=128')
    if variant == 'wide' and config.get('output_dim', 64) != 64:
        raise ValueError('this implementation requires wide output_dim=64')
    return variant


def verify_geometry_equal(model, base_state, *, allowed_geometry_prefixes=(),
                          allowed_geometry_parameters=()):
    """Compare every non-part/experiment state tensor, including buffers."""
    changed, checked, parameters = [], 0, 0
    state = model.state_dict()
    for name, reference in base_state.items():
        if name.startswith(PART_PREFIXES):
            continue
        checked += 1
        parameters += reference.numel()
        value = state.get(name)
        if value is None or value.shape != reference.shape or not torch.equal(value.detach().cpu(), reference):
            changed.append(name)
    allowed_parameters = set(allowed_geometry_parameters)
    unexpected = [name for name in changed
                  if not name.startswith(allowed_geometry_prefixes) and name not in allowed_parameters]
    # No training mode is allowed to change the SDF-only decoder/head. Shared
    # encoder changes can affect SDF values even when these heads stay frozen.
    unexpected.extend(name for name in changed if name.startswith(SDF_SPECIFIC_PREFIXES)
                      and name not in unexpected)
    sdf_head_changed = [name for name in changed if name.startswith(SDF_SPECIFIC_PREFIXES)]
    report = dict(frozen_geometry_equal=not changed, geometry_tensors_checked=checked,
                  geometry_elements_checked=parameters, geometry_changed_keys=changed,
                  allowed_geometry_prefixes=list(allowed_geometry_prefixes),
                  allowed_geometry_parameters=sorted(allowed_parameters),
                  sdf_specific_head_equal=not sdf_head_changed,
                  shared_backbone_equal=not any(not name.startswith(SDF_SPECIFIC_PREFIXES) for name in changed),
                  sdf_outputs_unchanged_guaranteed=not changed,
                  sdf_preservation_note=('All SDF-path state tensors equal the base.' if not changed else
                      'Shared backbone state differs from the base. Frozen SDF-specific heads do not guarantee unchanged SDF outputs.'),
                  unexpected_frozen_parameters_changed=unexpected,
                  method='torch.equal on every non-part/experiment tensor, including buffers')
    if unexpected:
        raise ValueError(f'adapter changed frozen geometry tensors: {unexpected[:8]}')
    return report


def load_model(checkpoint, device='cuda', *, base_checkpoint=None, return_info=False):
    """Strictly build a model; an adapter resolves its recorded base by default.

    ``base_checkpoint`` overrides the path stored in an adapter after files are
    moved. A full exported checkpoint has no runtime dependency on the base.
    ``return_info=True`` additionally returns JSON-compatible provenance.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    payload = _read_checkpoint(checkpoint)
    contract = payload.get('contract')
    info = dict(checkpoint=str(checkpoint), input_contract=contract)
    if contract == ADAPTER_CONTRACT:
        recorded = base_checkpoint if base_checkpoint is not None else payload.get('base_checkpoint')
        if not recorded:
            raise ValueError('adapter does not record a base checkpoint; provide base_checkpoint')
        base_path = Path(recorded).expanduser()
        if not base_path.is_absolute():
            base_path = checkpoint.parent / base_path
        base_path = base_path.resolve()
        base = _read_checkpoint(base_path)
        if base.get('contract') != CONTRACT:
            raise ValueError('an adapter requires an original unified_vecset_part_embedding_v2 base')
        config = read_config(payload['config'])
        base_config = read_config(base['config'])
        if (asdict(config.model) != asdict(base_config.model)
                or config.data.num_points != base_config.data.num_points
                or config.data.canonical_bound != base_config.data.canonical_bound):
            raise ValueError('adapter and base architectures or input normalization differ')
        model = PartAutoEncoder(config.model, config.data.num_points)
        model.load_state_dict(base['model'], strict=True)
        variant = _experiment(payload)
        configure_model(model, variant)
        state = model.state_dict()
        adapted = payload['trainable_state']
        for name, value in adapted.items():
            if name not in state or state[name].shape != value.shape or state[name].dtype != value.dtype:
                raise ValueError(f'unknown/incompatible adapter parameter: {name}')
            state[name] = value
        # All new parameters must be saved; otherwise a missing MLP would be
        # silently reinitialized even though the merged state loads strictly.
        missing = [name for name, _ in model.named_parameters()
                   if name.startswith('experiment_') and name not in adapted]
        if missing:
            raise ValueError(f'adapter is missing experimental parameters: {missing}')
        if variant == 'wide' and any(name not in adapted for name in ('part_to_outputs.1.weight', 'part_to_outputs.1.bias')):
            raise ValueError('wide adapter must contain the entire trained 64-dimensional linear head')
        model.load_state_dict(state, strict=True)
        arguments = payload.get('arguments', {})
        unfreeze_last = int(arguments.get('unfreeze_last', 0))
        train_mode = arguments.get('train_mode', 'head')
        if train_mode not in {'head', 'adapters', 'all'}:
            raise ValueError(f'adapter has unsupported train_mode: {train_mode!r}')
        if not 0 <= unfreeze_last <= len(model.layers):
            raise ValueError('adapter has invalid unfreeze_last')
        allowed = tuple(f'layers.{i}.' for i in range(len(model.layers) - unfreeze_last, len(model.layers)))
        # Exact parameter names allow shared parameters under "all" while
        # still rejecting changes to immutable buffers such as Fourier basis.
        allowed_parameters = tuple(name for name, _ in model.named_parameters()
                                   if not name.startswith(PART_PREFIXES + SDF_SPECIFIC_PREFIXES)) if train_mode == 'all' else ()
        head_only = unfreeze_last == 0 and train_mode != 'all'
        verification = verify_geometry_equal(model, base['model'], allowed_geometry_prefixes=allowed,
                                              allowed_geometry_parameters=allowed_parameters)
        info.update(base_checkpoint=str(base_path), adapter=str(checkpoint),
                    variant=variant, experiment_config=get_experiment_config(model),
                    step=payload.get('step'), loss_mode=payload.get('loss_mode'),
                    head_only=head_only, train_mode=train_mode,
                    shared_backbone_training_enabled=train_mode == 'all' or unfreeze_last > 0,
                    **verification)
        del base, state
    elif contract in {CONTRACT, OPTIMIZED_CONTRACT}:
        config = read_config(payload['config'])
        variant = _experiment(payload)
        if contract == CONTRACT and variant != 'baseline':
            raise ValueError('original checkpoint contract cannot contain a non-baseline architecture')
        model = PartAutoEncoder(config.model, config.data.num_points)
        configure_model(model, variant)
        model.load_state_dict(payload['model'], strict=True)
        verification = payload.get('geometry_verification') or {}
        info.update(variant=variant, experiment_config=get_experiment_config(model),
                    step=payload.get('step'), source=payload.get('source'),
                    train_mode=payload.get('train_mode'),
                    shared_backbone_training_enabled=payload.get('shared_backbone_training_enabled'),
                    geometry_verification=verification, **verification)
    else:
        raise ValueError(f'unsupported checkpoint contract: {contract!r}')
    model.gradient_checkpointing = False
    model = model.to(device).eval()
    del payload
    # Trainer arguments retained in full-checkpoint provenance can contain
    # pathlib.Path objects; inference metadata must remain JSON serializable.
    info = json.loads(json.dumps(info, ensure_ascii=False, default=str))
    return (model, config, info) if return_info else (model, config)


@contextmanager
def _cpu_deterministic_fps(device):
    # The CPU torch_cluster implementation uses a C RNG that torch.manual_seed
    # does not reset. Fixed first-point FPS makes repeated CPU inference exact.
    # CUDA retains the original seeded random-start FPS used in evaluation.
    if device.type != 'cpu':
        yield
        return
    import torch_cluster
    with _CPU_FPS_LOCK:
        original = torch_cluster.fps
        def fixed_start(*args, **kwargs):
            kwargs['random_start'] = False
            return original(*args, **kwargs)
        torch_cluster.fps = fixed_start
        try:
            yield
        finally:
            torch_cluster.fps = original


@torch.no_grad()
def predict_from_mesh(model, config, vertices, faces, *, seed=0, parts=None):
    """Area-sample the normalized mesh and return part embeddings, without GT."""
    local, frame = normalize_mesh(vertices, bound=config.data.canonical_bound)
    points, face_indices = sample_surface(local, faces, config.data.num_points, np.random.default_rng(seed))
    device = next(model.parameters()).device
    cuda_devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices), _cpu_deterministic_fps(device):
        torch.random.default_generator.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.default_generators[device.index].manual_seed(seed)
        with autocast_context(device, config.train.precision):
            embeddings = model({'points': torch.as_tensor(points, device=device)})['part_embeddings']
    z = embeddings.detach().float().cpu().numpy()
    output_dim = model.part_to_outputs[-1].out_features
    if output_dim not in {16, 64} or z.shape != (len(points), output_dim) or not np.isfinite(z).all():
        raise ValueError(f'expected finite [N,{output_dim}] part embeddings, got {z.shape}')
    result = dict(points=points, embeddings=z, point_face_indices=face_indices,
                  local_from_asset=np.asarray(frame['local_from_asset']),
                  asset_from_local=np.asarray(frame['asset_from_local']))
    if parts is not None:
        if not 1 <= parts <= len(points):
            raise ValueError('user-provided --parts must be between 1 and the sampled point count')
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits
        fit_ids = np.random.default_rng(seed).choice(len(points), min(len(points), max(4096, parts)), replace=False)
        with threadpool_limits(limits=8):
            cluster = KMeans(n_clusters=parts, n_init=5, max_iter=300, random_state=seed).fit(z[fit_ids])
            result['clusters'] = cluster.predict(z).astype(np.int32)
        result['cluster_count_user_provided'] = np.asarray(parts, dtype=np.int32)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='original/full checkpoint or trainer adapter best.pt/last.pt')
    parser.add_argument('--base-checkpoint', help='override an adapter\'s recorded base path')
    parser.add_argument('--mesh', required=True, help='triangle OBJ/PLY/GLB; no labels are read')
    parser.add_argument('--output', required=True, help='output .npz')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--parts', type=int, help='optional USER-PROVIDED K for KMeans; not inferred or GT-derived')
    args = parser.parse_args()
    torch.set_num_threads(8)
    model, config, info = load_model(args.checkpoint, args.device, base_checkpoint=args.base_checkpoint, return_info=True)
    import trimesh
    mesh = trimesh.load_mesh(args.mesh, process=False, skip_materials=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry() if hasattr(mesh, 'to_geometry') else mesh.dump(concatenate=True)
    prediction = predict_from_mesh(model, config, mesh.vertices, mesh.faces, seed=args.seed, parts=args.parts)
    destination = Path(args.output)
    if destination.suffix.lower() != '.npz':
        raise ValueError('--output must end in .npz')
    destination.parent.mkdir(parents=True, exist_ok=True)
    info.update(mesh=str(Path(args.mesh).resolve()), seed=args.seed,
                points=len(prediction['points']), embedding_dim=prediction['embeddings'].shape[1], gt_input=False,
                parts_source='user-provided --parts' if args.parts is not None else None,
                parts=args.parts, fps_policy='fixed first point on CPU; seeded random start on CUDA')
    prediction['metadata'] = np.asarray(json.dumps(info, ensure_ascii=False))
    np.savez_compressed(destination, **prediction)
    destination.with_suffix('.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(output=str(destination.resolve()), points=len(prediction['points']),
                          embedding_dim=info['embedding_dim'], parts=args.parts, parts_source=info['parts_source'])))


if __name__ == '__main__':
    main()
