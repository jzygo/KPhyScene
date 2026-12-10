"""Checkpoint restoration, conditioning batches and sampling utilities."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pipeline.config import PipelineConfig
import gc
from typing import Iterator


@contextmanager
def _checkpoint_initialization():
    """Avoid filling large random weights that strict checkpoint loads replace.

    Use only around construction immediately followed by a complete checkpoint
    restore. Constant initializers and computed buffers (e.g. RoPE) still run.
    This is scoped to the single-threaded model loader, never training.
    """
    import torch

    originals = {name: getattr(torch.nn.init, name) for name in ("uniform_", "normal_", "trunc_normal_")}
    def skip_large(original):
        def initialize(tensor, *args, **kwargs):
            if tensor.numel() >= 1_000_000:
                return tensor
            return original(tensor, *args, **kwargs)
        return initialize
    try:
        for name, original in originals.items():
            setattr(torch.nn.init, name, skip_large(original))
        yield
    finally:
        for name, original in originals.items():
            setattr(torch.nn.init, name, original)

def _chunks(values: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(values), max(1, int(size))):
        yield values[start : start + max(1, int(size))]


def _autocast(device: Any, precision: str):
    import torch

    if device.type != "cuda" or str(precision).lower() == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if str(precision).lower() == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except (ImportError, RuntimeError):
        pass


def _load_checkpoint(path: str | Path) -> Mapping[str, Any]:
    import torch

    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint must be a mapping: {checkpoint_path}")
    return payload


def _generation_config(config_path: str, checkpoint_path: str, module_name: str):
    """Restore model settings using the local paths and dataset selection."""
    from importlib import import_module

    module = import_module(module_name)
    value = module.load_config(config_path).to_dict()
    saved = _load_checkpoint(checkpoint_path).get("config", {})
    data = dict(saved.get("data", {}))
    data.pop("subsets", None)
    value["data"].update(data)
    for section in ("model", "train"):
        value[section].update(saved.get(section, {}))
    return module.resolve_paths(module.config_from_dict(value))


def _load_checkpoint_into(model: Any, path: str | Path) -> dict[str, Any]:
    import torch

    checkpoint_path = Path(path).expanduser()
    payload = _load_checkpoint(checkpoint_path)
    state = payload.get("model", payload)
    if not isinstance(state, Mapping):
        raise TypeError(f"checkpoint has no model state mapping: {checkpoint_path}")
    current = dict(model.named_parameters())
    expected = {
        name for name, parameter in current.items() if parameter.requires_grad
    }
    compatible = {
        name
        for name, value in state.items()
        if name in current
        and name in expected
        and torch.is_tensor(value)
        and tuple(value.shape) == tuple(current[name].shape)
    }
    missing = sorted(expected - compatible)
    if missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"{checkpoint_path} is missing {len(missing)} compatible trainable tensors: {preview}"
        )
    unexpected = sorted(set(state) - set(model.state_dict()))
    if unexpected:
        raise RuntimeError(f"{checkpoint_path} has incompatible tensors: {unexpected[:8]}")
    # Inference must restore every adapter, never use the training warm-start
    # loader which deliberately skips adapters in older checkpoint formats.
    model.load_state_dict(dict(state), strict=False)
    return {
        "path": str(checkpoint_path),
        "step": int(payload.get("step", -1)),
        "loaded_tensors": len(compatible),
    }


def _batched_grid_evidence(model: Any, objects: Sequence[Any], device: Any):
    import torch
    from multi_view_trellisv2_stage1.conditioning import build_grid_evidence

    grids, visible = [], []
    for obj in objects:
        grid, mask = build_grid_evidence(
            obj,
            grid_size=int(model.config.model.grid_size),
            feature_dim=int(model.config.model.dino_feature_dim),
            device=device,
        )
        grids.append(grid)
        visible.append(mask)
    return torch.stack(grids, dim=0), torch.stack(visible, dim=0)


def _batched_visual_evidence(objects: Sequence[Any], device: Any):
    import torch
    from multi_view_trellisv2_stage1.conditioning import object_visual_evidence

    values = [object_visual_evidence(obj, device="cpu") for obj in objects]
    counts = [0 if features is None else int(features.shape[0]) for features, _ in values]
    max_views = max(counts, default=0)
    if max_views == 0:
        return None, None
    template_features = next(features for features, _ in values if features is not None)
    batch_features = torch.zeros(
        (len(values), max_views, *template_features.shape[1:]),
        dtype=template_features.dtype,
        device=device,
    )
    cameras: dict[str, torch.Tensor] = {}
    keys = ("intrinsic", "camera_from_first", "camera_from_local", "visible", "image_size", "mask", "image_states", "prefix_tokens")
    template_cameras = next(camera for _, camera in values if camera is not None)
    for key in keys:
        if key not in template_cameras:
            continue
        value = template_cameras[key]
        cameras[key] = torch.zeros(
            (len(values), max_views, *value.shape[1:]),
            dtype=value.dtype,
            device=device,
        )
    # Plucker-ray construction evaluates padded camera slots before applying
    # their visibility mask, so padding must remain algebraically valid.
    if "intrinsic" in cameras:
        cameras["intrinsic"][...] = torch.eye(
            3, dtype=cameras["intrinsic"].dtype, device=device
        )
    for key in ("camera_from_first", "camera_from_local"):
        if key in cameras:
            cameras[key][...] = torch.eye(
                4, dtype=cameras[key].dtype, device=device
            )
    if "image_size" in cameras:
        cameras["image_size"][...] = template_cameras["image_size"][0].to(device)
    for batch_index, ((features, camera), count) in enumerate(zip(values, counts)):
        if features is None or camera is None or count == 0:
            continue
        batch_features[batch_index, :count] = features.to(device)
        for key, output in cameras.items():
            output[batch_index, :count] = camera[key].to(device)
    if "visible" in cameras:
        cameras["visible"] = cameras["visible"].bool()
    return batch_features, cameras


def _decoded_points_by_batch(decoded: Any) -> list[Any]:
    import torch

    value = torch.as_tensor(decoded).detach().float()
    if value.ndim != 5 or value.shape[1] != 1:
        raise ValueError(f"decoded stage1 occupancy must be [B,1,R,R,R], got {tuple(value.shape)}")
    records = []
    for volume in value[:, 0]:
        threshold = 0.5 if float(volume.min()) >= 0.0 and float(volume.max()) <= 1.0 else 0.0
        indices = torch.nonzero(volume >= threshold, as_tuple=False)
        size = int(volume.shape[0])
        points = (
            (indices.float() + 0.5) / float(size) - 0.5
            if len(indices)
            else volume.new_zeros((0, 3))
        )
        records.append(points.cpu())
    return records


def _sparse_cfg_rescale(model: Any, sample: Any, positive: Any, guided: Any, time_value: float):

    rescale = float(getattr(model.config.model, "guidance_rescale", 0.0))
    if rescale <= 0:
        return guided
    sigma = model.sigma_min + (1.0 - model.sigma_min) * float(time_value)
    x0_positive = (1.0 - model.sigma_min) * sample.feats - sigma * positive.feats
    x0_guided = (1.0 - model.sigma_min) * sample.feats - sigma * guided.feats
    output = x0_guided.clone()
    batch_ids = sample.coords[:, 0].long()
    for batch_index in range(int(sample.shape[0])):
        selected = batch_ids == batch_index
        pos_std = x0_positive[selected].float().std(correction=0).clamp_min(1.0e-6)
        guided_std = x0_guided[selected].float().std(correction=0).clamp_min(1.0e-6)
        output[selected] = (
            rescale * x0_guided[selected] * (pos_std / guided_std)
            + (1.0 - rescale) * x0_guided[selected]
        )
    return guided.replace(((1.0 - model.sigma_min) * sample.feats - output) / sigma)


def _stage1_config(config: PipelineConfig):
    value = _generation_config(
        config.paths.stage1_config, config.paths.stage1_checkpoint,
        "multi_view_trellisv2_stage1.config",
    )
    value.data.depth_noise_std = 0.0
    value.paths.staging_root = config.paths.dataset_root
    value.paths.dtt_checkpoint = config.paths.dtt_checkpoint
    value.paths.da3_checkpoint = config.depth.da3_checkpoint
    value.paths.dino_checkpoint = config.paths.dino_checkpoint
    value.paths.vecsetx_checkpoint = config.paths.vecsetx_checkpoint
    value.train.seed = int(config.inference.seed)
    value.model.denoise_steps = int(config.inference.stage1_steps)
    value.model.gradient_checkpointing = False
    value.data.view_buckets = list(config.inference.view_buckets)
    value.data.subsets = list(config.inference.subsets)
    value.data.max_objects = int(config.inference.max_objects)
    return value


def _stage2_configs(config: PipelineConfig):
    stage2 = _generation_config(
        config.paths.stage2_config, config.paths.stage2_checkpoint,
        "multi_view_trellisv2_stage2.config",
    )
    if config.inference.skip_material_inference:
        from multi_view_trellisv2_stage3.config import load_config, resolve_paths
        stage3 = resolve_paths(load_config(config.paths.stage3_config))
    else:
        stage3 = _generation_config(
            config.paths.stage3_config, config.paths.stage3_checkpoint,
            "multi_view_trellisv2_stage3.config",
        )
    for value, steps in (
        (stage2, config.inference.stage2_steps),
        (stage3, config.inference.stage3_steps),
    ):
        value.paths.staging_root = config.paths.dataset_root
        value.paths.dtt_checkpoint = config.paths.dtt_checkpoint
        value.data.max_objects = int(config.inference.max_objects)
        value.model.denoise_steps = int(steps)
        value.model.gradient_checkpointing = False
    return stage2, stage3

