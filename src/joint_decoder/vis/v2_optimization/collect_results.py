#!/usr/bin/env python3
"""Collect all short-run tune results without opening confirmation metrics."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/v2_optimization'))
    args = parser.parse_args()
    records = []
    for run in sorted(args.root.glob('r[1-9]_*')):
        config_path = run / 'run_config.json'
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text())
        arguments = config['arguments']
        for path in sorted(run.glob('eval_*/summary.json')):
            data = json.loads(path.read_text())
            metrics = data['summary']
            row = dict(run=run.name, step=int(path.parent.name.split('_')[1]),
                       architecture=arguments['variant'], loss=arguments['loss'],
                       train_mode=arguments.get('train_mode', 'head'),
                       unfreeze_last=arguments.get('unfreeze_last', 0),
                       seed=arguments['seed'], lr=arguments['lr'], batch_size=arguments['batch_size'],
                       temperature=arguments.get('temperature', .1),
                       hinge_margin=arguments.get('hinge_margin', .2),
                       data_manifest=arguments['data'],
                       trainable_parameters=config['trainable_parameters'],
                       report=str(path.relative_to(args.root)), **metrics)
            row['score'] = .5 * (row['ari'] + row['matched_part_miou'])
            records.append(row)
    records.sort(key=lambda r: r['score'], reverse=True)
    (args.root / 'tune_leaderboard.json').write_text(json.dumps(records, indent=2) + '\n')
    if records:
        with (args.root / 'tune_results.csv').open('w') as stream:
            writer = csv.DictWriter(stream, list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for row in records[:15]:
        print(f'{row["run"]:27s} {row["step"]:4d} ARI={row["ari"]:.4f} '
              f'mIoU={row["matched_part_miou"]:.4f} small={row["small_part_miou"]:.4f} score={row["score"]:.4f}')


if __name__ == '__main__':
    main()
