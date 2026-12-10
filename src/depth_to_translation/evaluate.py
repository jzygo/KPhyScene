"""One-shot evaluation helper for a saved depth-to-translation checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in {None, ""}:
    _SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))
    from depth_to_translation.config import DepthToTranslationConfig
    from depth_to_translation.data import DepthTranslationDataset
    from depth_to_translation.model import ObjectTranslationTransformer
    from depth_to_translation.train import _autocast, _model_inputs, _write_eval
else:
    from .config import DepthToTranslationConfig
    from .data import DepthTranslationDataset
    from .model import ObjectTranslationTransformer
    from .train import _autocast, _model_inputs, _write_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--config", default=None)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument(
        "--with-targets",
        action="store_true",
        help="Build bbox/mesh targets for visualisation; GT depth and cameras calibrate inputs in both modes.",
    )
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    config_value = payload.get("config", {})
    if args.config:
        import yaml
        config_value = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or config_value
    config = DepthToTranslationConfig.from_dict(config_value)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DepthTranslationDataset(config, device=device, require_depth=True)
    model = ObjectTranslationTransformer.from_config(config).to(device)
    try:
        model.load_state_dict(payload["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "The checkpoint has parameters incompatible with the current model."
        ) from exc
    model.eval()
    if args.with_targets:
        sample = dataset.sample(args.step, randomize_view_count=True, build_targets=True)
    else:
        sample = dataset.sample_observation(args.step, randomize_view_count=True)
    with torch.inference_mode():
        with _autocast(device, config.precision):
            prediction = model(*_model_inputs(sample, device))
    _write_eval(Path(config.output_dir), args.step, sample, prediction, dataset)


if __name__ == "__main__":
    main()
