#!/usr/bin/env python3
"""Export an explicitly selected adapter as a complete, optimizer-free model."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from inference_optimized import (ADAPTER_CONTRACT, CONTRACT, OPTIMIZED_CONTRACT,
                                 get_experiment_config, load_model)


def export_adapter(adapter_path, output_path, device='cpu', *, base_checkpoint=None):
    """Export full weights after strict loading and exact geometry comparison.

    No candidate is selected automatically. Existing files are never replaced.
    Baseline exports keep the original v2 contract and load with the original
    inference.py. Skip/local/wide use the optimized contract and require this
    directory's inference_optimized.py. Returns JSON-compatible provenance.
    """
    adapter_path = Path(adapter_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    adapted = torch.load(adapter_path, map_location='cpu', mmap=True, weights_only=False)
    if adapted.get('contract') != ADAPTER_CONTRACT:
        raise ValueError('export_adapter requires a trainer adapter checkpoint')
    model, config, info = load_model(adapter_path, device, base_checkpoint=base_checkpoint, return_info=True)
    variant = info['variant']
    verification = {key: info[key] for key in ('frozen_geometry_equal', 'geometry_tensors_checked',
                    'geometry_elements_checked', 'geometry_changed_keys', 'allowed_geometry_prefixes',
                    'allowed_geometry_parameters', 'unexpected_frozen_parameters_changed',
                    'sdf_specific_head_equal', 'shared_backbone_equal',
                    'sdf_outputs_unchanged_guaranteed', 'sdf_preservation_note', 'method')}
    source = dict(adapter=str(adapter_path), base_checkpoint=info['base_checkpoint'],
                  adapter_step=adapted.get('step'), loss_mode=adapted.get('loss_mode'),
                  training_arguments=adapted.get('arguments'), metrics=adapted.get('metrics'),
                  adapter_bytes=adapter_path.stat().st_size,
                  base_bytes=Path(info['base_checkpoint']).stat().st_size,
                  head_only=info['head_only'], train_mode=info['train_mode'],
                  shared_backbone_training_enabled=info['shared_backbone_training_enabled'])
    contract = CONTRACT if variant == 'baseline' else OPTIMIZED_CONTRACT
    payload = dict(contract=contract, config=config.to_dict(), variant=variant,
                   experiment_config=get_experiment_config(model),
                   model={name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()},
                   step=adapted.get('step'), source=source, geometry_verification=verification,
                   frozen_geometry_equal=verification['frozen_geometry_equal'],
                   train_mode=info['train_mode'],
                   shared_backbone_training_enabled=info['shared_backbone_training_enabled'],
                   sdf_specific_head_equal=verification['sdf_specific_head_equal'],
                   sdf_outputs_unchanged_guaranteed=verification['sdf_outputs_unchanged_guaranteed'],
                   sdf_preservation_note=verification['sdf_preservation_note'],
                   inference_implementation='original inference.py or inference_optimized.py' if variant == 'baseline'
                       else 'v2_optimization/inference_optimized.py')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(output_path) + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(output_path)
    return dict(output=str(output_path), contract=contract, variant=variant,
                frozen_geometry_equal=verification['frozen_geometry_equal'],
                sdf_outputs_unchanged_guaranteed=verification['sdf_outputs_unchanged_guaranteed'],
                sdf_preservation_note=verification['sdf_preservation_note'],
                geometry_verification=verification, source=source)


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--base-checkpoint', help='override a relocated base path')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(8)
    report = export_adapter(args.adapter, args.output, args.device, base_checkpoint=args.base_checkpoint)
    # Paths in trainer arguments are torch-serializable, but require str here.
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str) + '\n'
    Path(args.output).with_suffix('.export.json').write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
