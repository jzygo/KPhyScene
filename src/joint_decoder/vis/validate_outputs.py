#!/usr/bin/env python3
"""Audit mesh predictions, synchronized controls, and the actual GIF artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate'))
    args = parser.parse_args()
    selection = json.loads((args.output / 'selection.json').read_text())
    summary = json.loads((args.output / 'summary.json').read_text())
    assert len(summary) == len(selection['objects']) == 32
    assert {r['asset_id'] for r in summary} == {r['asset_id'] for r in selection['objects']}
    checked = []
    for row in summary:
        assert row['status'] == 'success'
        with np.load(args.output / row['prediction']) as d:
            assert len(d['faces']) == len(d['face_part_ids']) > 0
            assert len(np.unique(d['face_part_ids'])) == row['predicted_parts']
            assert d['faces'].max() < len(d['vertices'])
            for k in d.files:
                assert np.isfinite(d[k]).all(), (row['key'], k)
        with np.load(args.output / row['motion_controls']) as d:
            q = d['joint_values']
            assert q.shape == (row['frames'], row['predicted_motion_components'])
            for i, motion in enumerate(row['motions']):
                low, high = motion['range']
                assert np.allclose(q[:, i], low + d['phase'] * (high - low))
                assert np.ptp(q[:, i]) > 1e-6
            assert np.isfinite(d['world_transforms']).all()
            assert np.allclose(d['world_transforms'][..., 3, :], [0, 0, 0, 1])
        with Image.open(args.output / row['gif']) as gif:
            assert gif.size == tuple(row['size'])
            assert gif.n_frames == row['frames'], (row['key'], gif.n_frames)
            assert gif.info.get('loop') == 0
            frames, duration = [], 0
            for i in range(gif.n_frames):
                gif.seek(i)
                duration += gif.info.get('duration', 0)
                if i in (0, row['frames'] // 4, row['frames'] // 2):
                    # Exclude all captions and the phase slider: detect object motion itself.
                    frames.append(np.asarray(gif.convert('RGB'))[70:-40].astype(np.int16))
            assert abs(duration - row['frames'] * 1000 / row['fps']) <= 10
            image_change = max(float(np.abs(image - frames[0]).mean()) for image in frames[1:])
            if row['predicted_motion_components']:
                assert image_change > 0, row['key']
                assert any(p['max_vertex_displacement'] > 1e-6 for p in row['part_displacements'])
        checked.append(dict(key=row['key'], frames=row['frames'], duration_ms=duration,
                            predicted_motion_components=row['predicted_motion_components'],
                            object_region_pixel_change=image_change,
                            all_predicted_motion_components_synchronized=True))
    with Image.open(args.output / 'overview_all32.gif') as gif:
        assert gif.n_frames == summary[0]['frames']
        assert gif.size == (2048, 1024)
    report = dict(status='passed', objects=len(checked), gifs=len(checked),
                  predicted_motion_components=sum(r['predicted_motion_components'] for r in summary),
                  static_predictions=sum(r['predicted_motion_components'] == 0 for r in summary),
                  source_counts=selection['source_quota'], checks=checked)
    (args.output / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2))


if __name__ == '__main__':
    main()
