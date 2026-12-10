#!/usr/bin/env python3
"""Verify both models' embeddings, matched labels, metrics, and comparison files."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import adjusted_rand_score
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/data/jizy/phys_world_outputs/particulate/segmentation_comparison'))
    args = parser.parse_args()
    protocol = json.loads((args.output / 'protocol.json').read_text())
    report = json.loads((args.output / 'summary.json').read_text())
    selection = json.loads((args.output.parent / 'selection.json').read_text())
    rows = report['samples']
    assert len(rows) == 32
    assert protocol['checkpoint_step'] == 7000
    assert {r['asset_id'] for r in rows} == {r['asset_id'] for r in selection['objects']}
    checked = []
    for row in rows:
        assert row['status'] == 'success'
        with np.load(args.output / row['embeddings']) as d, np.load(args.output / row['mesh_labels']) as mesh:
            assert d['points'].shape == (8192, 3)
            assert d['partfield_embeddings'].shape == (8192, 448)
            assert d['v2_embeddings'].shape == (8192, 16)
            assert np.allclose(np.linalg.norm(d['v2_embeddings'], axis=1), 1, atol=2e-5)
            assert d['point_face_indices'].min() >= 0
            assert d['point_face_indices'].max() < len(mesh['faces'])
            assert len(np.unique(d['gt_labels'])) == row['sampled_part_count']
            assert np.array_equal(d['gt_part_ids'][d['gt_labels']],
                                  mesh['gt_face_parts'][d['point_face_indices']])
            for method, raw, aligned, face in [
                ('partfield', 'partfield_clusters', 'partfield_aligned', 'partfield_face_parts'),
                ('pointseg_v2', 'v2_clusters', 'v2_aligned', 'v2_face_parts'),
            ]:
                assert abs(adjusted_rand_score(d['gt_labels'], d[raw]) - row[method]['ari']) < 1e-10
                assert abs(float(np.mean(d[aligned] == d['gt_labels'])) - row[method]['matched_point_accuracy']) < 1e-10
                assert np.array_equal(mesh[face], d['gt_part_ids'][d[aligned][mesh['nearest_query_point']]])
            for archive in (d, mesh):
                for key in archive.files:
                    assert np.isfinite(archive[key]).all(), (row['key'], key)
        for name in ['comparison', 'point_comparison']:
            with Image.open(args.output / row[name]) as image:
                assert image.size == (1440, 1134)
                image.verify()
        folder = args.output / 'objects' / row['key']
        for method in ['gt', 'partfield', 'pointseg_v2']:
            glb = trimesh.load(folder / f'{method}.glb', force='mesh', process=False)
            assert len(glb.faces) == row['faces']
            ply = trimesh.load(folder / f'{method}_points.ply', process=False)
            assert len(ply.vertices) == 8192
        checked.append(dict(key=row['key'], status='passed', points=8192,
                            partfield_dim=448, v2_dim=16, oracle_k=row['sampled_part_count']))
    result = dict(status='passed', objects=32, comparison_images=64,
                  colored_meshes=96, colored_point_clouds=96,
                  same_objects_as_motion_gifs=True, checkpoint_step=7000,
                  mean_metrics=report['mean_metrics'], checks=checked)
    (args.output / 'validation_report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, indent=2))


if __name__ == '__main__':
    main()
