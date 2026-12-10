"""Resource acceptance only: real meshes, full optimizer steps or dense inference.

Run from the repository using the training environment. No quality metrics or
baseline/ablation runs are performed. The first optimizer step warms all states.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from omegaconf import OmegaConf
import torch

from joint_decoder.particulate.datasets import UnifiedArticulationDataset, collate_fn
from joint_decoder.train import build_model, weighted_loss


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move(item, device) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'infer'], required=True)
    parser.add_argument('--points', type=int, required=True)
    parser.add_argument('--source', default='Compat200')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', default='configs/train-unified-B.yaml')
    parser.add_argument('--checkpoint-point-ffn', action='store_true')
    args = parser.parse_args()
    np.random.seed(42); torch.manual_seed(42)
    config = OmegaConf.load(args.config)
    config.pat_graph.enabled = True
    config.pat_graph.checkpoint_point_ffn_4096 = args.checkpoint_point_ffn
    device = torch.device('cuda:0')
    model = build_model(config).to(device)
    root = config.dataset_args.datasets[0].root
    audit = json.load(open('/data/jizy/phys_world_outputs/new_particulate/validation/unified_adapter_audit.json'))
    row = next(row for row in audit['results'] if row['source'] == args.source)
    dataset = UnifiedArticulationDataset(root, args.points, cached_files=[row['asset_id']],
        sources=[args.source], num_cached_points=40000, max_parts=16,
        sharp_point_ratio=.5, resting_state_prob=1, normalize_points=True,
        normal_dropout_rate=.3 if args.mode == 'train' else 0,
        v3_config=OmegaConf.to_container(config.encoder_config, resolve=True),
        pat_graph_config=model.pat_graph_config)
    count = 2 if args.mode == 'train' else 1
    began = time.perf_counter()
    samples = [dataset[0] for _ in range(count)]
    geometry_seconds = time.perf_counter()-began
    diagnostics = [sample['pat_graph_geometry']['diagnostics'] for sample in samples]
    empty = []
    for sample in samples:
        graph = sample['pat_graph_geometry']
        owner = graph['pool_owner'].numpy()
        counts = np.bincount(owner[owner >= 0], minlength=len(graph['anchor_indices']))
        empty.append(float((counts == 0).mean()))
    batch = collate_fn(samples, max_parts=16)
    for key in ('all_points', 'all_part_ids', 'text_labels'):
        batch.pop(key, None)
    batch = move(batch, device)
    times, losses = [], []
    if args.mode == 'train':
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5.6e-5)
        def run():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                terms, _ = model(**batch, run_matching=True)
                loss = weighted_loss(terms, config)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss')
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            if not all(g is not None and torch.isfinite(g).all() for g in gradients):
                raise RuntimeError('missing/nonfinite trainable gradient')
            assert all(p.grad is None and not p.requires_grad for p in model.encoder.parameters())
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.)
            optimizer.step()
            return float(loss.detach())
    else:
        model.eval()
        inputs = {key: batch[key] for key in ('xyz', 'normals', 'v3_geometry', 'pat_graph_geometry')}
        def run():
            result = model.infer(**inputs)
            if len(result[0]['part_ids']) != args.points:
                raise RuntimeError('incorrect dense output length')
            if not np.isfinite(result[0]['closest_point_on_axis']).all():
                raise RuntimeError('nonfinite dense motion output')
            return None
    run()  # Warm optimizer states and CUDA kernels before resetting peak stats.
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        started = time.perf_counter()
        loss = run()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-started)
        if loss is not None:
            losses.append(loss)
    peak = torch.cuda.max_memory_allocated(device)/2**30
    result = dict(mode=args.mode, points=args.points, batch_size=count, source=args.source,
        asset_id=row['asset_id'], precision='bf16' if args.mode == 'train' else 'fp32',
        device=torch.cuda.get_device_name(device), peak_allocated_gib=peak,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
        geometry_seconds=geometry_seconds, model_seconds=times,
        end_to_end_seconds=geometry_seconds+float(np.median(times)), losses=losses,
        graph_diagnostics=diagnostics, empty_anchor_fraction=empty,
        checkpoint_point_ffn_4096=args.checkpoint_point_ffn,
        under_44_gib=peak < 44, finite=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if peak >= 44:
        raise RuntimeError('peak allocated memory exceeds 44 GiB acceptance threshold')


if __name__ == '__main__':
    main()
