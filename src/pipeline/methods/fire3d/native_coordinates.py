"""Resolve official native world coordinates in FIRE3D's own Python process."""
import argparse
import json
from pathlib import Path
import os
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "input-root", "protocol", "scene-id", "dataset", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.root)
    matrix = np.eye(4)
    if args.dataset == "scannetpp":
        from eval.unified_protocol import native_dataset_environment
        protocol = json.loads(Path(args.protocol).read_text())
        os.environ.update(native_dataset_environment(protocol, args.dataset, Path(args.input_root)))
        from eval.rendering.render_scannetpp_recon_views import scene_alignment, rotation_matrix
        _, _, _, center, angle, _ = scene_alignment(args.scene_id)
        matrix[:3, :3] = rotation_matrix(angle)
        pivot = np.r_[center, 0.]
        matrix[:3, 3] = pivot - matrix[:3, :3] @ pivot
    Path(args.output).write_text(json.dumps(dict(
        method="inverse_official_wall_alignment", mesh_or_box_fitting=False,
        native_prediction_to_dataset_world=np.linalg.inv(matrix).tolist())) + "\n")


if __name__ == "__main__":
    main()
