"""Small, lazy TRELLIS.2 stage-1 adapters.

The official stage-1 checkpoint is a dense flow model despite the historical
``SparseStructureFlowModel`` name: its state has shape ``[B, 8, 16, 16, 16]``.
This module deliberately keeps the integration surface narrow.  Importing it
does not import the optional TRELLIS extensions (or flash-attention); those are
loaded only when :func:`load_trellis_component` is called.

The helpers are also useful with tiny test doubles.  In particular, all flow
matching and Euler routines operate on ordinary PyTorch tensors and do not
require a CUDA device.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Mapping

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F


# Official TRELLIS.2 stage-1 contracts.  Keeping these constants in one place
# avoids silently creating a 64^3 latent when an input is accidentally passed
# to the flow rather than to the SS encoder.
SS_RESOLUTION = 16
SS_INPUT_CHANNELS = 8
SS_VOXEL_RESOLUTION = 64
SS_FEATURE_DIM = 1024
DEFAULT_SOURCE_RHO = 0.8
DEFAULT_SIGMA_MIN = 1.0e-5
SOURCE_RHO = DEFAULT_SOURCE_RHO
SIGMA_MIN = DEFAULT_SIGMA_MIN
# Familiar names used in preparation scripts.
LATENT_RESOLUTION = SS_RESOLUTION
LATENT_CHANNELS = SS_INPUT_CHANNELS
VOXEL_RESOLUTION = SS_VOXEL_RESOLUTION


def _normalise_prefix(path: str | Path) -> str:
    """Return a checkpoint prefix without ``.json``/``.safetensors``.

    ``models.from_pretrained`` expects the common prefix.  Accepting either a
    prefix or one of the two files makes command-line configuration less
    error-prone and costs no extra validation machinery.
    """

    value = str(Path(path).expanduser())
    for suffix in (".safetensors", ".json"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value


def _add_trellis_root(path: str | Path | None, checkpoint: str | Path) -> str | None:
    """Put a local TRELLIS package root on ``sys.path`` if one is supplied."""

    if path is None:
        # A local checkpoint normally lives below ``.../TRELLISv2/weights``.
        # Walk upward and use the first directory containing ``trellis2``.
        candidate = Path(str(checkpoint)).expanduser()
        if candidate.suffix in {".json", ".safetensors"}:
            candidate = candidate.parent
        for parent in (candidate, *candidate.parents):
            if (parent / "trellis2").is_dir():
                path = parent
                break
    if path is None:
        return None
    root_path = Path(path).expanduser().resolve()
    # Callers sometimes pass the package directory itself (``.../trellis2``)
    # rather than its import parent.  Python needs the latter on sys.path.
    if root_path.name == "trellis2" and root_path.is_dir():
        root_path = root_path.parent
    root = str(root_path)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _set_cpu_attention_backend(*, force_cpu: bool = False) -> None:
    """Select PyTorch SDPA before importing TRELLIS attention modules.

    The official package reads ``ATTN_BACKEND`` at module import time and its
    default is flash-attention.  CPU smoke tests should therefore choose SDPA
    before the lazy import.  An explicit user setting always wins.
    """

    if force_cpu and os.environ.get("ATTN_BACKEND", "").lower() in {
        "flash_attn",
        "flash",
    }:
        # A previous import may have selected flash-attention before the
        # caller explicitly requested CPU.  Switch to SDPA so this process
        # remains usable; an already-imported attention module still needs to
        # be reloaded by the caller, which is outside this lightweight loader.
        os.environ["ATTN_BACKEND"] = "sdpa"
        return
    if os.environ.get("ATTN_BACKEND"):
        return
    if force_cpu or not torch.cuda.is_available():
        os.environ["ATTN_BACKEND"] = "sdpa"


def _import_trellis_models(
    trellis_root: str | Path | None,
    checkpoint: str | Path,
    *,
    device: torch.device | str | None = None,
) -> ModuleType:
    force_cpu = isinstance(device, str) and device.lower().startswith("cpu")
    if isinstance(device, torch.device):
        force_cpu = device.type == "cpu"
    _set_cpu_attention_backend(force_cpu=force_cpu)
    _add_trellis_root(trellis_root, checkpoint)
    try:
        from trellis2 import models  # type: ignore
    except (ImportError, ModuleNotFoundError) as exc:
        root_hint = f" under {trellis_root!s}" if trellis_root else ""
        raise ImportError(
            "TRELLIS.2 is not importable%s; pass trellis_root pointing to "
            "the directory containing trellis2/" % root_hint
        ) from exc
    if force_cpu:
        # If another module imported TRELLIS before this lazy loader, changing
        # the environment variable alone is too late: attention reads a
        # module-level backend constant.  Updating that constant keeps CPU
        # calls safe without unloading any package modules.
        try:
            from trellis2.modules.attention import config as attention_config  # type: ignore

            attention_config.BACKEND = "sdpa"
        except (ImportError, AttributeError, ModuleNotFoundError):
            pass
    return models


def _construct_from_json(
    models: ModuleType,
    prefix: str,
    overrides: Mapping[str, Any] | None = None,
) -> nn.Module:
    config_path = Path(f"{prefix}.json")
    if not config_path.is_file():
        raise FileNotFoundError(
            f"TRELLIS component config is missing (expected {config_path})"
        )
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read TRELLIS component config: {config_path}") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("name"), str):
        raise ValueError(f"Invalid TRELLIS component config: {config_path}")
    args = payload.get("args", {})
    if not isinstance(args, Mapping):
        raise ValueError(f"Invalid constructor args in {config_path}")
    constructor = getattr(models, str(payload["name"]))
    if overrides:
        args = {**dict(args), **dict(overrides)}
    return constructor(**dict(args))


def _collapse_conv_nesting(key: str) -> str | None:
    """Return the flex_gemm checkpoint name for a spconv module key.

    The released TRELLIS.2 checkpoints were serialized with the flex_gemm
    sparse-conv backend, whose ``SparseConv3d`` owns its parameters directly
    (``.../conv1.weight``).  The spconv backend instead wraps the operator in
    an extra ``conv`` submodule (``.../conv1.conv.weight``), so dropping the
    final ``.conv.`` segment recovers the serialized name.
    """

    marker = ".conv."
    index = key.rfind(marker)
    if index < 0:
        return None
    return key[:index] + key[index + len(".conv"):]


def _load_component_state_dict(component: nn.Module, tensors_path: Path) -> dict[str, Any]:
    """Load a local safetensors checkpoint into ``component`` strictly.

    Every module key must resolve to a checkpoint tensor, either directly or
    through :func:`_collapse_conv_nesting`.  The official package helper loads
    with ``strict=False``, which silently left all spconv-backend conv keys
    randomly initialized on the flex_gemm-serialized release checkpoints (80
    tensors each for the stage-2 shape VAE encoder and decoder); this loader
    refuses that outcome loudly instead.

    One exception: buffers computed deterministically in ``__init__`` from
    constructor hyperparameters (e.g. the ``rope_phases`` rotary-embedding grid
    in ``SparseStructureFlowModel``) are not shipped in the official
    safetensors; for those the freshly computed value is kept and the skip is
    logged.  Missing *parameters* still fail loudly.
    """

    from safetensors.torch import load_file

    raw = load_file(str(tensors_path))
    model_state = component.state_dict()
    buffer_keys = set(dict(component.named_buffers()).keys())
    resolved: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    remapped: list[tuple[str, str]] = []
    unresolved: list[str] = []
    for key in model_state.keys():
        tensor = raw.get(key)
        if tensor is not None:
            resolved[key] = tensor
            consumed.add(key)
            continue
        candidate = _collapse_conv_nesting(key)
        if candidate is not None and candidate in raw:
            resolved[key] = raw[candidate]
            consumed.add(candidate)
            remapped.append((key, candidate))
        else:
            unresolved.append(key)
    computed_buffers = [key for key in unresolved if key in buffer_keys]
    if computed_buffers:
        for key in computed_buffers:
            resolved[key] = model_state[key]
        print(
            f"[trellis-loader] {type(component).__name__}: kept "
            f"{len(computed_buffers)} init-computed buffer(s) absent from the "
            f"checkpoint: {computed_buffers}",
            file=sys.stderr,
        )
    unresolved = [key for key in unresolved if key not in buffer_keys]
    if unresolved:
        preview = ", ".join(unresolved[:8]) + (" ..." if len(unresolved) > 8 else "")
        raise RuntimeError(
            f"TRELLIS component {type(component).__name__} has {len(unresolved)} "
            f"state keys with no tensor in {tensors_path}: {preview}.  Refusing "
            "to leave them randomly initialized; check that the checkpoint "
            "matches this architecture and sparse-conv backend."
        )
    component.load_state_dict(resolved, strict=True)
    unused = sorted(set(raw) - consumed)
    if remapped:
        print(
            f"[trellis-loader] {type(component).__name__}: remapped "
            f"{len(remapped)} sparse-conv tensors from flex_gemm checkpoint "
            f"naming (e.g. {remapped[0][0]} <- {remapped[0][1]})",
            file=sys.stderr,
        )
    if unused:
        print(
            f"[trellis-loader] {type(component).__name__}: {len(unused)} "
            f"checkpoint tensors are unused (e.g. {unused[0]})",
            file=sys.stderr,
        )
    return {"loaded": len(resolved), "remapped": len(remapped), "unused": unused}


def load_trellis_component(
    checkpoint: str | Path | nn.Module,
    *,
    trellis_root: str | Path | None = None,
    load_weights: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    eval_mode: bool = True,
    **model_kwargs: Any,
) -> nn.Module:
    """Lazily load one official TRELLIS component.

    Parameters
    ----------
    checkpoint:
        A local common prefix (``foo.json`` + ``foo.safetensors`` are
        accepted), a Hugging Face-style ``org/repo/path`` name, or an already
        constructed module (the latter is handy for CPU tests).
    trellis_root:
        Directory containing the ``trellis2`` Python package.  It is inserted
        into ``sys.path`` only during this call.
    load_weights:
        If false, instantiate from the local JSON only.  This is useful on DDP
        peers that receive the parameters by broadcast and for architecture
        smoke tests.
    """

    # The official JSON constructor uses strings such as ``"bfloat16"``;
    # reserve the typed ``dtype`` argument for an actual post-load tensor cast
    # and forward string values as constructor overrides.
    if dtype is not None and not isinstance(dtype, torch.dtype):
        model_kwargs.setdefault("dtype", dtype)
        dtype = None
    if isinstance(checkpoint, nn.Module):
        component = checkpoint
    else:
        prefix = _normalise_prefix(checkpoint)
        models = _import_trellis_models(trellis_root, prefix, device=device)
        local_config = Path(f"{prefix}.json").is_file()
        if not load_weights:
            if not local_config:
                raise FileNotFoundError(
                    "load_weights=False requires a local component JSON: "
                    f"{prefix}.json"
                )
            component = _construct_from_json(models, prefix, model_kwargs)
        elif local_config and Path(f"{prefix}.safetensors").is_file():
            # Construct exactly like the package helper, then load the tensors
            # through the strict remapping loader.  ``models.from_pretrained``
            # uses ``load_state_dict(..., strict=False)``, which silently
            # skipped every spconv-backend conv key on the flex_gemm-serialized
            # release checkpoints and trained this project's stage-2 targets
            # with randomly initialized VAE convolutions.
            component = _construct_from_json(models, prefix, model_kwargs)
            _load_component_state_dict(component, Path(f"{prefix}.safetensors"))
        elif local_config:
            # A local JSON next to a missing tensor file is almost always a
            # typo in a checkpoint path.  Do not let ``from_pretrained``
            # reinterpret the path as a Hugging Face repository (which leads
            # to a much less useful index/split error).
            raise FileNotFoundError(
                "TRELLIS component weights are missing (expected "
                f"{prefix}.safetensors)"
            )
        else:
            # The package helper also handles a Hugging Face component name.
            # Remote names keep the official strict=False semantics because the
            # tensors are not locally addressable here; every checkpoint used
            # by this project is a local prefix and therefore goes through the
            # strict loader above.
            component = models.from_pretrained(prefix, **model_kwargs)
    if not isinstance(component, nn.Module):
        raise TypeError(f"TRELLIS loader returned {type(component).__name__}, expected nn.Module")
    if device is not None:
        component = component.to(device=device)
    if dtype is not None:
        component = component.to(dtype=dtype)
        if hasattr(component, "dtype"):
            try:
                component.dtype = dtype
            except Exception:
                pass
    if eval_mode:
        component.eval()
    return component


def load_ss_encoder(
    checkpoint: str | Path,
    *,
    freeze: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load the frozen official 64^3 -> 8x16^3 SS encoder."""

    encoder = load_trellis_component(checkpoint, **kwargs)
    if freeze:
        encoder.requires_grad_(False)
        encoder.eval()
    return encoder


def load_ss_decoder(
    checkpoint: str | Path,
    *,
    freeze: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load the official 8x16^3 -> 64^3 SS decoder."""

    decoder = load_trellis_component(checkpoint, **kwargs)
    if freeze:
        decoder.requires_grad_(False)
        decoder.eval()
    return decoder


# Readable aliases for code that calls the component by its paper name.
load_structure_encoder = load_ss_encoder
load_structure_decoder = load_ss_decoder


@dataclass
class Stage1Components:
    """The three dense components used by the new stage-1 pipeline."""

    flow: nn.Module
    encoder: nn.Module
    decoder: nn.Module

    def __iter__(self):
        yield self.flow
        yield self.encoder
        yield self.decoder

    def __len__(self) -> int:
        return 3

    def __getitem__(self, key: int | str) -> nn.Module:
        if isinstance(key, str):
            return self.as_dict()[key]
        return (self.flow, self.encoder, self.decoder)[key]

    def as_dict(self) -> dict[str, nn.Module]:
        return {"flow": self.flow, "encoder": self.encoder, "decoder": self.decoder}


def load_stage1_components(
    trellis_root: str | Path | None = None,
    flow_checkpoint: str | Path | None = None,
    encoder_checkpoint: str | Path | None = None,
    decoder_checkpoint: str | Path | None = None,
    load_weights: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    flow_kwargs: Mapping[str, Any] | None = None,
    encoder_kwargs: Mapping[str, Any] | None = None,
    decoder_kwargs: Mapping[str, Any] | None = None,
    load_flow_weights: bool | None = None,
) -> Stage1Components:
    """Load flow, SS encoder and SS decoder using the official defaults.

    ``*_kwargs`` are constructor overrides applied to both the weighted and
    architecture-only paths.  In particular, passing
    ``flow_kwargs={"use_checkpoint": True}`` enables activation checkpointing
    for full 1.3B-parameter fine-tuning without changing the checkpoint file.
    """

    if trellis_root is None:
        candidate = flow_checkpoint or encoder_checkpoint or decoder_checkpoint
        if candidate is None:
            raise ValueError(
                "trellis_root or at least one component checkpoint is required"
            )
        candidate_path = Path(str(candidate)).expanduser()
        root = next(
            (
                parent
                for parent in (candidate_path.parent, *candidate_path.parents)
                if (parent / "trellis2").is_dir()
            ),
            candidate_path.parent,
        ).resolve()
    else:
        root = Path(trellis_root).expanduser().resolve()
        if root.name == "trellis2" and root.is_dir():
            root = root.parent
    flow_checkpoint = flow_checkpoint or root / "weights/TRELLISv2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16"
    encoder_checkpoint = encoder_checkpoint or root / "weights/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
    decoder_checkpoint = decoder_checkpoint or root / "weights/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
    return Stage1Components(
        flow=load_trellis_component(
            flow_checkpoint,
            trellis_root=root,
            load_weights=load_weights if load_flow_weights is None else load_flow_weights,
            device=device,
            dtype=dtype,
            **dict(flow_kwargs or {}),
        ),
        encoder=load_ss_encoder(
            encoder_checkpoint,
            trellis_root=root,
            load_weights=load_weights,
            device=device,
            dtype=dtype,
            **dict(encoder_kwargs or {}),
        ),
        decoder=load_ss_decoder(
            decoder_checkpoint,
            trellis_root=root,
            load_weights=load_weights,
            device=device,
            dtype=dtype,
            **dict(decoder_kwargs or {}),
        ),
    )


def _as_batch_points(points: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if points.ndim == 2 and points.shape[-1] == 3:
        return points[None], True
    if points.ndim == 3 and points.shape[-1] == 3:
        return points, False
    raise ValueError(f"points must have shape [N,3] or [B,N,3], got {tuple(points.shape)}")


def points_to_occupancy(
    points: torch.Tensor,
    *,
    resolution: int = SS_VOXEL_RESOLUTION,
    bounds: tuple[float, float] = (-0.5, 0.5),
    dtype: torch.dtype = torch.float32,
    squeeze_batch: bool = False,
) -> torch.Tensor:
    """Voxelise points into ``[B,1,resolution,resolution,resolution]``.

    A single ``[N,3]`` input is treated as batch size one; set
    ``squeeze_batch=True`` only when a four-dimensional ``[1,R,R,R]`` result
    is explicitly desired.

    Coordinates use the same convention as TRELLIS mesh preprocessing:
    ``-0.5`` is the lower cube face and ``+0.5`` the upper face.  Values on
    either boundary are clipped to the nearest valid voxel; points outside
    the cube are ignored.  This helper intentionally performs no smoothing.
    """

    batch_points, squeezed = _as_batch_points(points)
    resolution = int(resolution)
    if resolution < 1:
        raise ValueError("resolution must be positive")
    low, high = (float(bounds[0]), float(bounds[1]))
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("bounds must be finite and increasing")
    finite = torch.isfinite(batch_points).all(dim=-1)
    inside = finite & (batch_points >= low).all(dim=-1) & (batch_points <= high).all(dim=-1)
    scaled = (batch_points - low) / (high - low) * resolution
    indices = torch.floor(scaled).to(torch.long).clamp(0, resolution - 1)
    occupancy = torch.zeros(
        (batch_points.shape[0], 1, resolution, resolution, resolution),
        dtype=dtype,
        device=batch_points.device,
    )
    for batch_index in range(batch_points.shape[0]):
        valid = inside[batch_index]
        if bool(valid.any()):
            xyz = indices[batch_index, valid]
            occupancy[batch_index, 0, xyz[:, 0], xyz[:, 1], xyz[:, 2]] = 1
    # Keep a batch axis by default so the result can be passed directly to
    # ``encode_ss``.  ``squeeze_batch=True`` retains the convenient historical
    # [1,R,R,R] form for callers that explicitly request it.
    return occupancy[0] if squeezed and squeeze_batch else occupancy


def encode_ss(
    encoder: nn.Module,
    occupancy: torch.Tensor,
    *,
    sample_posterior: bool = False,
    inference: bool = True,
) -> torch.Tensor:
    """Encode a 64^3 occupancy tensor into the official 8x16^3 latent."""

    if occupancy.ndim != 5 or occupancy.shape[1] != 1:
        raise ValueError(
            "occupancy must have shape [B,1,D,H,W], got "
            f"{tuple(occupancy.shape)}"
        )
    encoded_input = occupancy.to(dtype=torch.float32)

    def call() -> Any:
        # Official SparseStructureEncoder exposes ``sample_posterior``.  A
        # tiny CPU test double often only accepts the tensor, so retry that
        # minimal signature when the keyword is unsupported.
        try:
            return encoder(encoded_input, sample_posterior=sample_posterior)
        except TypeError as exc:
            message = str(exc)
            if "sample_posterior" not in message and "unexpected keyword" not in message:
                raise
            return encoder(encoded_input)

    autocast_off = (
        torch.autocast(device_type=encoded_input.device.type, enabled=False)
        if encoded_input.device.type in {"cuda", "cpu"}
        else nullcontext()
    )
    if inference:
        with torch.no_grad(), autocast_off:
            latent = call()
    else:
        latent = call()
    if isinstance(latent, (tuple, list)):
        latent = latent[0]
    elif isinstance(latent, Mapping):
        for key in ("latent", "z", "mean", "output"):
            if key in latent:
                latent = latent[key]
                break
    if not torch.is_tensor(latent):
        raise TypeError("SS encoder must return a tensor")
    return latent


def decode_ss(
    decoder: nn.Module,
    latent: torch.Tensor,
    *,
    threshold: float | None = None,
    inference: bool = True,
) -> torch.Tensor:
    """Decode an SS latent; optionally return a binary occupancy mask."""

    if latent.ndim != 5:
        raise ValueError(
            "latent must have shape [B,C,D,H,W], got " f"{tuple(latent.shape)}"
        )
    expected_channels = getattr(decoder, "latent_channels", None)
    if expected_channels is not None and int(expected_channels) != int(latent.shape[1]):
        raise ValueError(
            f"latent channel count {latent.shape[1]} differs from decoder's "
            f"{int(expected_channels)}"
        )

    decoder_input = latent
    try:
        input_dtype = next(decoder.input_layer.parameters()).dtype
        decoder_input = latent.to(dtype=input_dtype)
    except (AttributeError, StopIteration):
        pass

    def call() -> Any:
        return decoder(decoder_input)

    autocast_off = (
        torch.autocast(device_type=latent.device.type, enabled=False)
        if latent.device.type in {"cuda", "cpu"}
        else nullcontext()
    )
    if inference:
        with torch.no_grad(), autocast_off:
            decoded = call()
    else:
        decoded = call()
    if isinstance(decoded, (tuple, list)):
        decoded = decoded[0]
    elif isinstance(decoded, Mapping):
        for key in ("occupancy", "decoded", "output", "x"):
            if key in decoded:
                decoded = decoded[key]
                break
    if not torch.is_tensor(decoded):
        raise TypeError("SS decoder must return a tensor")
    if threshold is not None:
        decoded = decoded >= float(threshold)
    return decoded


# Descriptive aliases used by callers that prefer the full name.
encode_structure = encode_ss
decode_structure = decode_ss
encode_occupancy = encode_ss
decode_occupancy = decode_ss


def _broadcast_support(
    support: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor:
    if support is None:
        return torch.zeros_like(reference)
    value = torch.as_tensor(support, device=reference.device, dtype=reference.dtype)
    # A support map is commonly saved in any of these forms:
    #   scalar, [R,R,R], [B,R,R,R], [B,1,R,R,R], or [B,R**3].
    # Normalize those forms explicitly; blindly prepending singleton axes can
    # accidentally align a per-batch vector with the final spatial axis.
    if value.ndim == 0 or value.numel() == 1 or tuple(value.shape) == tuple(reference.shape):
        if value.numel() == 1 and value.ndim:
            value = value.reshape(())
        return torch.broadcast_to(value, reference.shape)
    ref_ndim = reference.ndim
    batch = int(reference.shape[0]) if ref_ndim else 1
    spatial = tuple(int(v) for v in reference.shape[2:]) if ref_ndim >= 2 else ()
    spatial_size = math.prod(spatial) if spatial else 1
    # A one-value-per-batch vector is useful even for flattened dummy latents.
    if value.ndim == 1 and value.shape[0] == batch:
        value = value.reshape((batch,) + (1,) * (ref_ndim - 1))
    elif ref_ndim >= 3 and tuple(value.shape) == spatial:
        value = value.reshape((1, 1, *spatial))
    elif ref_ndim >= 3 and value.ndim == len(spatial) + 1 and tuple(value.shape[1:]) == spatial:
        # [B,R,R,R] or [1,R,R,R]
        value = value.unsqueeze(1)
    elif ref_ndim >= 3 and value.ndim == 1 and value.numel() == spatial_size:
        value = value.reshape((1, 1, *spatial))
    elif ref_ndim >= 3 and value.ndim == 2 and value.shape[-1] == spatial_size:
        value = value.reshape((value.shape[0], 1, *spatial))
    elif ref_ndim >= 3 and value.ndim == 3 and value.shape[1] == 1 and value.shape[-1] == spatial_size:
        value = value.reshape((value.shape[0], 1, *spatial))
    elif value.ndim > ref_ndim:
        raise ValueError(
            "support must be scalar or spatial/batch-shaped; got "
            f"{tuple(value.shape)} for latent {tuple(reference.shape)}"
        )
    try:
        return torch.broadcast_to(value, reference.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"support shape {tuple(value.shape)} cannot broadcast to "
            f"latent shape {tuple(reference.shape)}"
        ) from exc


def _broadcast_batch_parameter(
    value: torch.Tensor | float,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Broadcast a scalar or one-value-per-batch parameter over a latent."""

    result = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if result.ndim == 0:
        return result
    if result.numel() == 1:
        return result.reshape(())
    if result.numel() == reference.shape[0]:
        return result.reshape((reference.shape[0],) + (1,) * (reference.ndim - 1))
    try:
        return torch.broadcast_to(result, reference.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"parameter shape {tuple(result.shape)} cannot broadcast to "
            f"latent shape {tuple(reference.shape)}"
        ) from exc


def compose_source(
    partial_latent: torch.Tensor,
    support: torch.Tensor | None = None,
    rho: float | torch.Tensor = DEFAULT_SOURCE_RHO,
    noise: torch.Tensor | None = None,
    confidence: torch.Tensor | None = None,
    C: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct the partial-geometry flow source.

    ``source = rho*C*partial + (1-rho*C)*noise``.  ``C`` is intentionally not
    hard-clamped here: the caller's confidence construction remains visible,
    and tests/ablations can use soft values outside the nominal range without
    this helper changing their semantics.
    """

    if support is None:
        support = confidence if confidence is not None else C
    if not torch.is_tensor(partial_latent):
        raise TypeError("partial_latent must be a torch.Tensor")
    noise_value = torch.randn_like(partial_latent) if noise is None else torch.as_tensor(noise)
    if noise_value.shape != partial_latent.shape:
        raise ValueError(
            f"noise shape {tuple(noise_value.shape)} differs from partial latent "
            f"{tuple(partial_latent.shape)}"
        )
    noise_value = noise_value.to(device=partial_latent.device, dtype=partial_latent.dtype)
    confidence = _broadcast_support(support, partial_latent)
    rho_value = _broadcast_batch_parameter(rho, partial_latent)
    coefficient = rho_value * confidence
    return coefficient * partial_latent + (1.0 - coefficient) * noise_value


@dataclass
class FlowMatchingPair:
    """A source-conditioned flow training tuple.

    Iteration yields ``(source, x_t, target)`` for concise callers while the
    named fields retain the sampled noise/timestep for diagnostics.
    """

    source: torch.Tensor
    x_t: torch.Tensor
    target: torch.Tensor
    noise: torch.Tensor
    timestep: torch.Tensor
    sigma: torch.Tensor

    def __iter__(self):
        yield self.source
        yield self.x_t
        yield self.target

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> torch.Tensor:
        return (self.source, self.x_t, self.target)[index]

    @property
    def sigma_vector(self) -> torch.Tensor:
        """Return one sigma value per batch element."""

        return self.sigma.reshape(self.sigma.shape[0])


def flow_matching_pair(
    clean_latent: torch.Tensor,
    partial_latent: torch.Tensor,
    support: torch.Tensor | None = None,
    timestep: torch.Tensor | float = 0.0,
    rho: float | torch.Tensor = DEFAULT_SOURCE_RHO,
    sigma_min: float = DEFAULT_SIGMA_MIN,
    noise: torch.Tensor | None = None,
    confidence: torch.Tensor | None = None,
    C: torch.Tensor | None = None,
) -> FlowMatchingPair:
    """Prepare the source-conditioned TRELLIS flow-matching objective."""

    if not torch.is_tensor(clean_latent) or not torch.is_tensor(partial_latent):
        raise TypeError("clean_latent and partial_latent must be torch tensors")
    if clean_latent.shape != partial_latent.shape:
        raise ValueError(
            "clean and partial latents must have the same shape: "
            f"{tuple(clean_latent.shape)} != {tuple(partial_latent.shape)}"
        )
    if clean_latent.ndim < 2:
        raise ValueError("latents must include a batch dimension")
    if not 0.0 <= float(sigma_min) < 1.0:
        raise ValueError("sigma_min must be in [0,1)")
    batch = int(clean_latent.shape[0])
    time = torch.as_tensor(timestep, device=clean_latent.device, dtype=clean_latent.dtype)
    if time.ndim == 0:
        time = time.expand(batch)
    elif time.ndim == 2 and time.shape[-1] == 1:
        time = time[:, 0]
    elif time.numel() == batch:
        time = time.reshape(batch)
    if time.ndim != 1 or time.shape[0] != batch:
        raise ValueError(f"timestep must have shape [B], got {tuple(time.shape)}")
    noise_value = torch.randn_like(clean_latent) if noise is None else torch.as_tensor(noise)
    if noise_value.shape != clean_latent.shape:
        raise ValueError("noise must match latent shape")
    noise_value = noise_value.to(device=clean_latent.device, dtype=clean_latent.dtype)
    if support is None:
        support = confidence if confidence is not None else C
    source = compose_source(partial_latent, support, rho=rho, noise=noise_value)
    view_shape = (batch,) + (1,) * (clean_latent.ndim - 1)
    t = time.reshape(view_shape)
    sigma = torch.as_tensor(float(sigma_min), device=clean_latent.device, dtype=clean_latent.dtype) + (
        1.0 - float(sigma_min)
    ) * t
    x_t = (1.0 - t) * clean_latent + sigma * source
    target = (1.0 - float(sigma_min)) * source - clean_latent
    return FlowMatchingPair(source, x_t, target, noise_value, time, sigma)


# Compatibility aliases make the mathematical helper discoverable under the
# names used by older training prototypes.
build_flow_matching_pair = flow_matching_pair
make_flow_matching_pair = flow_matching_pair
prepare_flow_matching = flow_matching_pair
flow_matching = flow_matching_pair
make_source = compose_source
build_source = compose_source
source_from_partial = compose_source
make_partial_source = compose_source
flow_matching_source = compose_source


def _normalise_grid_features(
    features: torch.Tensor,
    *,
    batch: int,
    resolution: int,
    feature_dim: int,
) -> torch.Tensor:
    """Convert common grid layouts to ``[B,L,D]`` in flow token order."""

    if not torch.is_tensor(features):
        features = torch.as_tensor(features)

    if features.ndim == 2 and batch == 1 and features.shape[0] == resolution**3:
        features = features.unsqueeze(0)
    if features.ndim == 3:
        if features.shape[0] != batch or features.shape[1] != resolution**3:
            raise ValueError(
                "flattened grid features must have shape "
                f"[B,{resolution**3},D], got {tuple(features.shape)}"
            )
        if features.shape[-1] != feature_dim:
            raise ValueError(
                f"grid feature width {features.shape[-1]} differs from {feature_dim}"
            )
        return features
    if features.ndim != 5:
        raise ValueError(
            "grid_features must be [B,L,D], [B,R,R,R,D] or [B,D,R,R,R], got "
            f"{tuple(features.shape)}"
        )
    if features.shape[0] != batch:
        raise ValueError("grid feature batch does not match latent batch")
    if tuple(features.shape[1:4]) == (resolution, resolution, resolution):
        if features.shape[-1] != feature_dim:
            raise ValueError("grid feature width differs from projection width")
        return features.reshape(batch, resolution**3, feature_dim)
    if tuple(features.shape[2:]) == (resolution, resolution, resolution):
        if features.shape[1] != feature_dim:
            raise ValueError("channel-first grid feature width differs from projection width")
        return features.permute(0, 2, 3, 4, 1).reshape(batch, resolution**3, feature_dim)
    raise ValueError(
        "grid_features spatial shape does not match flow resolution "
        f"{resolution}: {tuple(features.shape)}"
    )


def _invoke_flow_module(
    module: nn.Module,
    latent: torch.Tensor,
    timestep: torch.Tensor,
    cond: Any = None,
    **kwargs: Any,
) -> Any:
    """Call a flow/test double across the common ``(x,t[,cond])`` APIs."""
    call_kwargs = dict(kwargs)
    # ``grid_features`` is an optional adapter argument.  A plain dummy flow
    # should still be callable when it does not declare that keyword; dropping
    # it is preferable to making CPU smoke tests depend on a specific
    # signature.  Preserve all other user kwargs.
    kw_variants = [
        call_kwargs,
        {
            key: value
            for key, value in call_kwargs.items()
            if key not in {"grid_features", "grid_feature", "features", "grid"}
        },
    ]
    attempts: list[tuple[str, dict[str, Any]]] = []
    for variant in kw_variants:
        if cond is not None:
            attempts.append(("pos", variant))
        attempts.append(("kw", variant))
        attempts.append(("none", variant))
    last_error: TypeError | None = None
    for cond_mode, variant in attempts:
        try:
            if cond_mode == "pos":
                return module(latent, timestep, cond, **variant)
            if cond_mode == "kw":
                return module(latent, timestep, cond=cond, **variant)
            return module(latent, timestep, **variant)
        except TypeError as exc:
            message = str(exc).lower()
            signature_error = any(
                token in message
                for token in (
                    "unexpected keyword",
                    "positional argument",
                    "required positional",
                    "takes ",
                )
            ) or ("missing" in message and "argument" in message)
            if not signature_error:
                raise
            last_error = exc
    # ``nn.Identity`` and similarly tiny probes may expose only ``forward(x)``.
    try:
        return module(latent)
    except TypeError as exc:
        message = str(exc).lower()
        if not any(token in message for token in ("positional argument", "required positional", "takes ")):
            raise
        last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("flow invocation did not produce an output")


@contextmanager
def inference_condition_cache(flow):
    """Cache immutable conditioning for one Euler solve, never during training.

    The caller must keep conditioning and model weights unchanged inside this
    scope. Strong tensor references prevent identity reuse; scope exit frees
    every cached K/V, including when a model/export raises.
    """
    if flow.training or torch.is_grad_enabled():
        raise RuntimeError("conditioning cache requires eval mode and disabled gradients")
    modules = [flow, *(m for m in flow.modules()
                       if m is not flow and isinstance(m, PCOSSoftBiasedCrossAttention))]
    previous = [getattr(m, "_inference_condition_cache", None) for m in modules]
    try:
        for module in modules:
            module._inference_condition_cache = {}
        yield
    finally:
        for module, old in zip(modules, previous):
            if old is None:
                del module._inference_condition_cache
            else:
                module._inference_condition_cache = old


class PCOSSoftBiasedCrossAttention(nn.Module):
    """Pretrained cross-attention with an optional zero-gated spatial branch."""

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        if getattr(original, "_type", None) != "cross":
            raise TypeError("Only TRELLIS cross-attention modules can be adapted")
        self.num_heads = int(original.num_heads)
        self.head_dim = int(original.head_dim)
        self.qk_rms_norm = bool(original.qk_rms_norm)
        # Reuse the original submodules under their original names, so loaded
        # TRELLIS weights and fine-tuning checkpoints keep identical keys.
        self.to_q = original.to_q
        self.to_kv = original.to_kv
        self.to_out = original.to_out
        self.spatial_gate = nn.Parameter(self.to_q.weight.new_zeros(()))
        if self.qk_rms_norm:
            self.q_rms_norm = original.q_rms_norm
            self.k_rms_norm = original.k_rms_norm

    def forward(
        self,
        value: torch.Tensor,
        context: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
        spatial_token_counts: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        batch, latent_count, channels = value.shape
        condition_count = int(context.shape[1])
        query = self.to_q(value).reshape(
            batch, latent_count, self.num_heads, self.head_dim
        )
        cache = getattr(self, "_inference_condition_cache", None)
        if self.training or torch.is_grad_enabled():
            cache = None
        cached = cache.get("kv") if cache is not None else None
        if cached is not None and cached[0] is context and cached[1] == query.dtype:
            key, attended_value = cached[2:]
        else:
            key, attended_value = self.to_kv(context).reshape(
                batch, condition_count, 2, self.num_heads, self.head_dim
            ).unbind(dim=2)
            if self.qk_rms_norm:
                key = self.k_rms_norm(key)
            if cache is not None:
                cache["kv"] = (context, query.dtype, key, attended_value)
        if self.qk_rms_norm:
            query = self.q_rms_norm(query)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        attended_value = attended_value.permute(0, 2, 1, 3)
        if attention_bias is not None:
            if attention_bias.ndim == 2:
                if attention_bias.shape != (batch, condition_count):
                    raise ValueError("attention bias does not match [B, condition_tokens]")
                attention_bias = attention_bias[:, None, None, :]
            elif attention_bias.ndim == 3:
                if attention_bias.shape[0] != batch or attention_bias.shape[1] not in {1, latent_count} or attention_bias.shape[2] != condition_count:
                    raise ValueError("attention bias does not match [B, latent_tokens, condition_tokens]")
                attention_bias = attention_bias[:, None, :, :]
            else:
                raise ValueError("attention_bias must have shape [B,T] or [B,L,T]")
            attention_bias = attention_bias.to(device=query.device, dtype=query.dtype)
        if spatial_token_counts is None:
            output = F.scaled_dot_product_attention(
                query, key, attended_value, attn_mask=attention_bias, dropout_p=0.0)
        elif batch == 1:
            # Training packs one object without padding. Slice K/V instead of
            # computing both modalities twice over the full masked context.
            if torch.is_tensor(spatial_token_counts) and spatial_token_counts.shape != (1,):
                raise ValueError("spatial token counts must have shape [B]")
            count = int(spatial_token_counts)
            if not 0 <= count < condition_count:
                raise ValueError("spatial token counts must leave at least one visual token")
            visual_output = F.scaled_dot_product_attention(
                query, key[:, :, count:], attended_value[:, :, count:],
                attn_mask=None if attention_bias is None else attention_bias[..., count:],
                dropout_p=0.0)
            spatial_output = (
                F.scaled_dot_product_attention(
                    query, key[:, :, :count], attended_value[:, :, :count],
                    attn_mask=None if attention_bias is None else attention_bias[..., :count],
                    dropout_p=0.0)
                if count else torch.zeros_like(visual_output)
            )
            # Keep even a zero gate in the graph, including empty spatial input.
            output = visual_output + self.spatial_gate.to(query.dtype) * spatial_output
        else:
            counts = spatial_token_counts.to(device=query.device)
            if counts.shape != (batch,) or bool(((counts < 0) | (counts >= condition_count)).any()):
                raise ValueError("spatial token counts must leave at least one visual token")
            spatial = (torch.arange(condition_count, device=query.device)[None] < counts[:, None])[:, None, None]
            bias = (query.new_zeros((batch, 1, 1, condition_count))
                    if attention_bias is None else attention_bias)
            visual_output = F.scaled_dot_product_attention(
                query, key, attended_value,
                attn_mask=bias.masked_fill(spatial, -torch.inf), dropout_p=0.0)
            # Older SDPA kernels yield NaN for an all-masked row. Give empty
            # spatial rows a dummy visible token, then discard their output.
            spatial_valid = spatial | ((counts == 0)[:, None, None, None]
                                       & (torch.arange(condition_count, device=query.device) == 0))
            spatial_output = F.scaled_dot_product_attention(
                query, key, attended_value,
                attn_mask=bias.masked_fill(~spatial_valid, -torch.inf), dropout_p=0.0)
            spatial_output = spatial_output * (counts > 0)[:, None, None, None]
            # Separate softmaxes: zero-valued spatial tokens in a joint
            # softmax would still dilute RGB attention. The gate alone is
            # zero-initialized, so it can learn immediately on the first step.
            output = visual_output + self.spatial_gate.to(query.dtype) * spatial_output
        output = output.permute(0, 2, 1, 3).reshape(batch, latent_count, channels)
        return self.to_out(output)


def _is_official_dense_flow(flow: nn.Module) -> bool:
    return all(
        hasattr(flow, name)
        for name in ("input_layer", "t_embedder", "blocks", "out_layer")
    )


def enable_pcos_soft_attention_bias(flow: nn.Module) -> None:
    """Replace only official cross-attention call sites, preserving weights."""

    if not _is_official_dense_flow(flow):
        return
    for block in flow.blocks:
        cross_attention = getattr(block, "cross_attn", None)
        if (
            cross_attention is not None
            and not isinstance(cross_attention, PCOSSoftBiasedCrossAttention)
        ):
            block.cross_attn = PCOSSoftBiasedCrossAttention(cross_attention)


def _pcos_biased_block_forward(
    block: nn.Module,
    value: torch.Tensor,
    modulation: torch.Tensor,
    context: torch.Tensor,
    attention_bias: torch.Tensor | None,
    phases: torch.Tensor | None,
    spatial_token_counts: torch.Tensor | int | None = None,
) -> torch.Tensor:
    """Mirror ``ModulatedTransformerCrossBlock`` with a biased MCA call."""

    if getattr(block, "share_mod", False):
        shifts = (block.modulation + modulation).type(modulation.dtype).chunk(6, dim=1)
    else:
        shifts = block.adaLN_modulation(modulation).chunk(6, dim=1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = shifts
    norm_mod = (getattr(block, "_inference_norm_mod", None)
                if not block.training and not torch.is_grad_enabled()
                and value.is_cuda and torch.is_autocast_enabled() else None)
    if norm_mod is not None:
        hidden = norm_mod(value, scale_msa, shift_msa, block.norm1.eps)
    else:
        hidden = block.norm1(value)
        hidden = hidden * (1 + scale_msa[:, None]) + shift_msa[:, None]
    hidden = block.self_attn(hidden, phases=phases)
    value = value + hidden * gate_msa[:, None]
    hidden = block.norm2(value)
    value = value + block.cross_attn(hidden, context, attention_bias, spatial_token_counts)
    if norm_mod is not None:
        hidden = norm_mod(value, scale_mlp, shift_mlp, block.norm3.eps)
    else:
        hidden = block.norm3(value)
        hidden = hidden * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
    return value + block.mlp(hidden) * gate_mlp[:, None]


def _pcos_biased_block(
    block: nn.Module,
    value: torch.Tensor,
    modulation: torch.Tensor,
    context: torch.Tensor,
    attention_bias: torch.Tensor | None,
    phases: torch.Tensor | None,
    spatial_token_counts: torch.Tensor | int | None = None,
) -> torch.Tensor:
    if not getattr(block, "use_checkpoint", False) or not torch.is_grad_enabled():
        return _pcos_biased_block_forward(
            block, value, modulation, context, attention_bias, phases, spatial_token_counts
        )

    def run(
        current: torch.Tensor,
        current_modulation: torch.Tensor,
        current_context: torch.Tensor,
        current_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return _pcos_biased_block_forward(
            block,
            current,
            current_modulation,
            current_context,
            current_bias,
            phases,
            spatial_token_counts,
        )

    return torch.utils.checkpoint.checkpoint(
        run,
        value,
        modulation,
        context,
        attention_bias,
        use_reentrant=False,
    )


def forward_with_pcos_soft_attention_bias(
    flow: nn.Module,
    latent: torch.Tensor,
    timestep: torch.Tensor,
    cond: Any,
    attention_bias: torch.Tensor | None,
    spatial_token_counts: torch.Tensor | None = None,
) -> Any:
    """Run official flow with packed attention masks and optional spatial gates."""

    if (attention_bias is None and spatial_token_counts is None) or not _is_official_dense_flow(flow):
        return _invoke_flow_module(flow, latent, timestep, cond)
    if not torch.is_tensor(cond):
        raise TypeError("soft attention bias requires a dense tensor condition")
    enable_pcos_soft_attention_bias(flow)
    if latent.device.type == "cpu":
        _set_cpu_attention_backend(force_cpu=True)
        try:
            from trellis2.modules.attention import config as attention_config  # type: ignore

            attention_config.BACKEND = "sdpa"
        except (ImportError, AttributeError, ModuleNotFoundError):
            pass
    resolution = int(getattr(flow, "resolution", SS_RESOLUTION))
    in_channels = int(getattr(flow, "in_channels", SS_INPUT_CHANNELS))
    expected = (latent.shape[0], in_channels, resolution, resolution, resolution)
    if tuple(latent.shape) != expected:
        raise ValueError(f"latent shape mismatch: {tuple(latent.shape)} != {expected}")
    if attention_bias is not None and (attention_bias.ndim != 2 or attention_bias.shape != cond.shape[:2]):
        raise ValueError("attention_bias must have shape [B, condition_tokens]")
    try:
        from trellis2.modules.utils import manual_cast
    except (ImportError, ModuleNotFoundError):
        manual_cast = lambda value, target_dtype: value if torch.is_autocast_enabled() else value.to(target_dtype)

    value = latent.flatten(2).transpose(1, 2).contiguous()
    value = flow.input_layer(value)
    if getattr(flow, "pe_mode", None) == "ape" and hasattr(flow, "pos_emb"):
        value = value + flow.pos_emb[None]
    modulation = flow.t_embedder(timestep)
    if getattr(flow, "share_mod", False):
        modulation = flow.adaLN_modulation(modulation)
    target_dtype = getattr(flow, "dtype", value.dtype)
    if not isinstance(target_dtype, torch.dtype):
        target_dtype = value.dtype
    value = manual_cast(value, target_dtype)
    modulation = manual_cast(modulation, target_dtype)
    context = manual_cast(cond, target_dtype)
    if attention_bias is not None:
        attention_bias = manual_cast(attention_bias, target_dtype)
    if latent.shape[0] == 1 and spatial_token_counts is not None:
        if spatial_token_counts.shape != (1,):
            raise ValueError("spatial token counts must have shape [B]")
        cache = getattr(flow, "_inference_condition_cache", None)
        if flow.training or torch.is_grad_enabled():
            cache = None
        cached = cache.get("metadata") if cache is not None else None
        if cached is not None and cached[0] is spatial_token_counts and cached[1] is attention_bias:
            spatial_token_counts, attention_bias = cached[2:]
        else:
            original_counts, original_bias = spatial_token_counts, attention_bias
            # Resolve once per solve for immutable inference conditioning.
            spatial_token_counts = int(spatial_token_counts.item())
            if attention_bias is not None and not attention_bias.requires_grad and not bool(attention_bias.any()):
                attention_bias = None  # Unmasked SDPA can use the Flash backend.
            if cache is not None:
                cache["metadata"] = (original_counts, original_bias, spatial_token_counts, attention_bias)
    phases = getattr(flow, "rope_phases", None)
    for block in flow.blocks:
        value = _pcos_biased_block(
            block, value, modulation, context, attention_bias, phases, spatial_token_counts
        )
    value = manual_cast(value, latent.dtype)
    value = F.layer_norm(value, value.shape[-1:])
    value = flow.out_layer(value)
    out_channels = int(getattr(flow, "out_channels", value.shape[-1]))
    return value.transpose(1, 2).reshape(
        latent.shape[0], out_channels, resolution, resolution, resolution
    ).contiguous()


class GridFeatureFlowWrapper(nn.Module):
    """Inject aggregated DINO grid features into the official flow input.

    The projection is added after TRELLIS' latent input projection and spatial
    positional embedding, exactly at one token per 16^3 latent cell.  Missing
    ``grid_features`` preserves the original flow computation bit-for-bit
    (apart from the ordinary module wrapper), which makes loading a pretrained
    checkpoint safe before the new adapter has learned useful weights.
    """

    def __init__(
        self,
        flow: nn.Module,
        *,
        feature_dim: int = SS_FEATURE_DIM,
        projection: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.flow = flow
        inferred_feature_dim = getattr(projection, "in_features", None)
        if (
            inferred_feature_dim is not None
            and int(feature_dim) == SS_FEATURE_DIM
        ):
            feature_dim = int(inferred_feature_dim)
        self.feature_dim = int(feature_dim)
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        hidden = int(
            getattr(flow, "model_channels", getattr(flow, "hidden_size", 0))
        )
        if hidden < 1:
            # Tiny test doubles often expose only an input layer.  Infer the
            # width from it before requiring a model-specific attribute.
            input_layer = getattr(flow, "input_layer", None)
            hidden = int(getattr(input_layer, "out_features", 0))
        if hidden < 1:
            # Generic test doubles (for example ``nn.Identity``) have no
            # hidden-width metadata.  Their adapter can safely be identity
            # width; the official flow always takes the metadata branch.
            hidden = self.feature_dim
        self.hidden_dim = hidden
        self.grid_feature_projection = projection if projection is not None else nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.hidden_dim),
        )

    @property
    def resolution(self) -> int:
        return int(getattr(self.flow, "resolution", SS_RESOLUTION))

    @property
    def base_flow(self) -> nn.Module:
        """Underlying pretrained flow module."""

        return self.flow

    @property
    def adapter(self) -> nn.Module:
        return self.grid_feature_projection

    @property
    def in_channels(self) -> int:
        return int(getattr(self.flow, "in_channels", SS_INPUT_CHANNELS))

    @property
    def out_channels(self) -> int:
        return int(getattr(self.flow, "out_channels", self.in_channels))

    @property
    def model_channels(self) -> int:
        """Hidden token width of the wrapped DiT when it is exposed."""

        return int(getattr(self.flow, "model_channels", self.hidden_dim))

    @property
    def cond_channels(self) -> int:
        return int(getattr(self.flow, "cond_channels", 0))

    @property
    def dtype(self) -> torch.dtype:
        value = getattr(self.flow, "dtype", None)
        if isinstance(value, torch.dtype):
            return value
        try:
            return next(self.flow.parameters()).dtype
        except StopIteration:
            return torch.get_default_dtype()

    def _project_grid(
        self,
        grid_features: torch.Tensor,
        *,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        flat = _normalise_grid_features(
            grid_features,
            batch=batch,
            resolution=self.resolution,
            feature_dim=self.feature_dim,
        ).to(device=device)
        try:
            adapter_dtype = next(self.grid_feature_projection.parameters()).dtype
            flat = flat.to(dtype=adapter_dtype)
        except StopIteration:
            pass
        # Keep the adapter's parameters in their native dtype under ordinary
        # (non-autocast) CPU execution, while CUDA autocast chooses bf16/fp16
        # as it does for the rest of the pretrained flow.
        projected = self.grid_feature_projection(flat)
        return projected.to(dtype=dtype)

    def _forward_official(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
        cond: Any,
        grid_features: torch.Tensor | None,
    ) -> torch.Tensor:
        """Mirror ``SparseStructureFlowModel.forward`` with one added term."""

        flow = self.flow
        if latent.device.type == "cpu":
            _set_cpu_attention_backend(force_cpu=True)
            try:
                from trellis2.modules.attention import config as attention_config  # type: ignore

                attention_config.BACKEND = "sdpa"
            except (ImportError, AttributeError, ModuleNotFoundError):
                pass
        resolution = self.resolution
        expected = (latent.shape[0], self.in_channels, resolution, resolution, resolution)
        if tuple(latent.shape) != expected:
            raise ValueError(f"latent shape mismatch: {tuple(latent.shape)} != {expected}")
        # Importing these utilities here keeps module import CPU/dummy-safe.
        try:
            from trellis2.modules.utils import manual_cast
        except (ImportError, ModuleNotFoundError):
            manual_cast = lambda value, target_dtype: value if torch.is_autocast_enabled() else value.to(target_dtype)

        h = latent.view(*latent.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = flow.input_layer(h)
        if getattr(flow, "pe_mode", None) == "ape" and hasattr(flow, "pos_emb"):
            h = h + flow.pos_emb[None]
        if grid_features is not None:
            h = h + self._project_grid(
                grid_features,
                batch=latent.shape[0],
                device=latent.device,
                dtype=h.dtype,
            )
        modulation = flow.t_embedder(timestep)
        if getattr(flow, "share_mod", False):
            modulation = flow.adaLN_modulation(modulation)
        target_dtype = getattr(flow, "dtype", h.dtype)
        if not isinstance(target_dtype, torch.dtype):
            target_dtype = h.dtype
        h = manual_cast(h, target_dtype)
        modulation = manual_cast(modulation, target_dtype)
        if isinstance(cond, list):
            # Official sparse flows accept VarLenTensor lists, but stage-1's
            # dense SS flow normally receives a single tensor.  Leave list
            # conversion to the package when available and otherwise pass it
            # through for a test double.
            try:
                from trellis2.modules import sparse as sp

                cond = sp.VarLenTensor.from_tensor_list(cond)
            except (ImportError, AttributeError, ModuleNotFoundError):
                pass
        cond = manual_cast(cond, target_dtype) if torch.is_tensor(cond) else cond
        phases = getattr(flow, "rope_phases", None)
        for block in flow.blocks:
            try:
                h = block(h, modulation, cond, phases)
            except TypeError as exc:
                message = str(exc).lower()
                if not any(
                    token in message
                    for token in ("positional argument", "required positional", "takes ")
                ):
                    raise
                h = block(h, modulation, cond)
        h = manual_cast(h, latent.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = flow.out_layer(h)
        out_channels = int(
            getattr(
                flow,
                "out_channels",
                getattr(getattr(flow, "out_layer", None), "out_features", latent.shape[1]),
            )
        )
        return h.permute(0, 2, 1).reshape(
            latent.shape[0], out_channels, resolution, resolution, resolution
        ).contiguous()

    def forward(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
        cond: Any = None,
        grid_features: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Run flow with optional ``[fi, mu, sigma]`` grid evidence."""

        if grid_features is None:
            # Accept the short names used by a few early training scripts;
            # explicit ``grid_features`` always takes precedence.
            for alias in ("features", "grid_feature", "grid"):
                if alias in kwargs:
                    grid_features = kwargs.pop(alias)
                    break
        if not torch.is_tensor(timestep):
            timestep = torch.as_tensor(timestep, device=latent.device, dtype=torch.float32)
        elif timestep.device != latent.device:
            timestep = timestep.to(device=latent.device)
        if timestep.ndim == 0:
            timestep = timestep.expand(int(latent.shape[0]))
        elif timestep.numel() == 1 and int(latent.shape[0]) != 1:
            timestep = timestep.reshape(()).expand(int(latent.shape[0]))

        # Official flow modules expose this complete set of attributes.  The
        # explicit path avoids passing an unknown keyword to their forward.
        official = all(
            hasattr(self.flow, name)
            for name in ("input_layer", "t_embedder", "blocks", "out_layer")
        )
        if official:
            # With no adapter input, delegate directly so every official
            # detail (including sparse condition handling and autocast) stays
            # exactly as in the pretrained implementation.
            if grid_features is None:
                return _invoke_flow_module(
                    self.flow, latent, timestep, cond, **kwargs
                )
            # The official flow has no adapter keyword.  Once grid evidence is
            # present, run the mirrored path below so it is guaranteed to be
            # added to the token stream rather than silently dropped by a
            # signature fallback.
            return self._forward_official(latent, timestep, cond, grid_features)

        # Generic test-double path.  A dummy that understands grid_features
        # receives it directly; a minimal ``forward(x,t,cond)`` remains usable
        # when no adapter features are supplied.
        if grid_features is not None:
            try:
                return _invoke_flow_module(
                    self.flow,
                    latent,
                    timestep,
                    cond,
                    grid_features=grid_features,
                    **kwargs,
                )
            except TypeError as exc:
                if "grid_features" not in str(exc):
                    raise
        return _invoke_flow_module(self.flow, latent, timestep, cond, **kwargs)


# Short aliases likely to be used by training scripts.
GridConditionedFlow = GridFeatureFlowWrapper
PartialConditionedFlow = GridFeatureFlowWrapper


def _unwrap_velocity(value: Any) -> torch.Tensor:
    if isinstance(value, Mapping):
        for key in ("velocity", "pred_v", "v", "pred", "output", "sample"):
            if key in value:
                value = value[key]
                break
    elif not torch.is_tensor(value):
        for key in ("velocity", "pred_v", "v", "output"):
            if hasattr(value, key):
                value = getattr(value, key)
                break
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not torch.is_tensor(value):
        raise TypeError(f"flow model must return a tensor velocity, got {type(value).__name__}")
    return value


def _call_flow(
    model: nn.Module,
    latent: torch.Tensor,
    time: torch.Tensor,
    cond: Any,
    kwargs: Mapping[str, Any],
) -> torch.Tensor:
    call_kwargs = dict(kwargs)
    attention_bias = call_kwargs.pop("attention_bias", None)
    spatial_token_counts = call_kwargs.pop("spatial_token_counts", None)
    if attention_bias is None:
        output = _invoke_flow_module(model, latent, time, cond, **call_kwargs)
    else:
        output = forward_with_pcos_soft_attention_bias(
            model, latent, time, cond, attention_bias, spatial_token_counts
        )
    return _unwrap_velocity(output)


@torch.no_grad()
def euler_sample(
    model: nn.Module,
    source: torch.Tensor | None = None,
    cond: Any = None,
    steps: int = 50,
    rescale_t: float = 1.0,
    time_scale: float = 1000.0,
    grid_features: torch.Tensor | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    negative_cond: Any = None,
    neg_cond: Any = None,
    guidance_strength: float = 1.0,
    sigma_min: float = DEFAULT_SIGMA_MIN,
    return_trajectory: bool = False,
    return_dict: bool = False,
    noise: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | SamplerResult:
    """Euler-integrate the source-conditioned flow from ``t=1`` to ``0``.

    The initial state is the supplied source itself.  In particular, partial
    geometry is *not* re-added at each step.  ``time_scale=1000`` matches the
    official TRELLIS sampler; setting it to one is convenient for normalized
    dummy models.
    """

    if source is None:
        source = noise
    if source is not None and not torch.is_tensor(source):
        source = torch.as_tensor(source)
    if source is None:
        raise TypeError("source/noise must be a torch.Tensor")
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be positive")
    sigma_min = float(sigma_min)
    if not math.isfinite(sigma_min) or not 0.0 <= sigma_min < 1.0:
        raise ValueError("sigma_min must be finite and in [0,1)")
    if not math.isfinite(float(rescale_t)) or float(rescale_t) <= 0.0:
        raise ValueError("rescale_t must be finite and positive")
    if negative_cond is None:
        negative_cond = neg_cond
    latent = source.clone()
    batch = int(latent.shape[0]) if latent.ndim else 1
    kwargs = dict(model_kwargs or {})
    if grid_features is not None:
        kwargs["grid_features"] = grid_features
    # Match trellis2.pipelines.samplers.FlowEulerSampler exactly.
    sequence = torch.linspace(
        1.0,
        0.0,
        steps + 1,
        device=latent.device,
        dtype=torch.float64,
    )
    if float(rescale_t) != 1.0:
        sequence = float(rescale_t) * sequence / (
            1.0 + (float(rescale_t) - 1.0) * sequence
        )
    trajectory: list[torch.Tensor] = []
    clean_trajectory: list[torch.Tensor] = []
    sequence = sequence.tolist()
    for index in range(steps):
        t_value = float(sequence[index])
        t_prev = float(sequence[index + 1])
        time = torch.full(
            (batch,),
            t_value * float(time_scale),
            device=latent.device,
            dtype=torch.float32,
        )
        velocity = _call_flow(model, latent, time, cond, kwargs)
        if negative_cond is not None:
            negative_velocity = _call_flow(model, latent, time, negative_cond, kwargs)
            velocity = negative_velocity + float(guidance_strength) * (
                velocity - negative_velocity
            )
        if velocity.shape != latent.shape:
            raise ValueError(
                f"flow velocity shape {tuple(velocity.shape)} differs from source "
                f"{tuple(latent.shape)}"
            )
        if return_dict:
            clean_trajectory.append(
                (1.0 - sigma_min) * latent
                - (sigma_min + (1.0 - sigma_min) * t_value) * velocity
            )
        latent = latent - (t_value - t_prev) * velocity
        if return_trajectory or return_dict:
            trajectory.append(latent.clone())
    if return_dict:
        # Keep the functional API tensor-first while offering the official
        # sampler's dictionary shape to callers that request it.
        return SamplerResult(
            samples=latent,
            pred_x_t=trajectory,
            pred_x_0=clean_trajectory,
        )
    if return_trajectory:
        return latent, trajectory
    return latent


# A small class-shaped facade matching ``trellis2.pipelines.samplers``.  The
# functional helper above is easier for the new trainer, while this facade is
# useful when reusing existing TRELLIS evaluation snippets that expect
# ``sampler.sample(...)["samples"]``.
class SamplerResult(dict):
    """Dict with attribute access, mirroring ``easydict.EasyDict`` output."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class FlowEulerSampler:
    def __init__(self, sigma_min: float = DEFAULT_SIGMA_MIN) -> None:
        self.sigma_min = float(sigma_min)
        if not math.isfinite(self.sigma_min) or not 0.0 <= self.sigma_min < 1.0:
            raise ValueError("sigma_min must be finite and in [0,1)")

    # Keep the conversion helpers exposed by the official TRELLIS sampler.
    # They are useful for diagnostics and make this facade drop-in compatible
    # with existing stage-1 evaluation snippets.
    def _eps_to_xstart(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        if x_t.shape != eps.shape:
            raise ValueError("x_t and eps must have identical shapes")
        return (x_t - (self.sigma_min + (1.0 - self.sigma_min) * t) * eps) / (1.0 - t)

    def _xstart_to_eps(self, x_t: torch.Tensor, t: torch.Tensor, x_0: torch.Tensor) -> torch.Tensor:
        if x_t.shape != x_0.shape:
            raise ValueError("x_t and x_0 must have identical shapes")
        return (x_t - (1.0 - t) * x_0) / (
            self.sigma_min + (1.0 - self.sigma_min) * t
        )

    def _v_to_xstart_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_t.shape != v.shape:
            raise ValueError("x_t and velocity must have identical shapes")
        eps = (1.0 - t) * v + x_t
        x_0 = (1.0 - self.sigma_min) * x_t - (
            self.sigma_min + (1.0 - self.sigma_min) * t
        ) * v
        return x_0, eps

    def _pred_to_xstart(self, x_t: torch.Tensor, t: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.sigma_min) * x_t - (
            self.sigma_min + (1.0 - self.sigma_min) * t
        ) * pred

    def _xstart_to_pred(self, x_t: torch.Tensor, t: torch.Tensor, x_0: torch.Tensor) -> torch.Tensor:
        return ((1.0 - self.sigma_min) * x_t - x_0) / (
            self.sigma_min + (1.0 - self.sigma_min) * t
        )

    def _inference_model(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: float | torch.Tensor,
        cond: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if torch.is_tensor(t):
            normalized = t.to(device=x_t.device, dtype=torch.float32)
            if normalized.ndim == 0:
                normalized = normalized.expand(int(x_t.shape[0]))
            elif normalized.numel() == 1 and int(x_t.shape[0]) != 1:
                normalized = normalized.reshape(()).expand(int(x_t.shape[0]))
            else:
                normalized = normalized.reshape(int(x_t.shape[0]))
            time = normalized * 1000.0
        else:
            time = torch.full(
                (int(x_t.shape[0]),),
                float(t) * 1000.0,
                device=x_t.device,
                dtype=torch.float32,
            )
        return _call_flow(model, x_t, time, cond, kwargs)

    def _get_model_prediction(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: float | torch.Tensor,
        cond: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_v = self._inference_model(model, x_t, t, cond, **kwargs)
        if torch.is_tensor(t):
            normalized = t.to(device=x_t.device, dtype=x_t.dtype)
            if normalized.ndim == 0:
                normalized = normalized.expand(int(x_t.shape[0]))
            elif normalized.numel() == 1 and int(x_t.shape[0]) != 1:
                normalized = normalized.reshape(()).expand(int(x_t.shape[0]))
            else:
                normalized = normalized.reshape(int(x_t.shape[0]))
        else:
            normalized = torch.full(
                (int(x_t.shape[0]),),
                float(t),
                device=x_t.device,
                dtype=x_t.dtype,
            )
        view_shape = (int(x_t.shape[0]),) + (1,) * (x_t.ndim - 1)
        normalized = normalized.reshape(view_shape)
        pred_x_0, pred_eps = self._v_to_xstart_eps(x_t, normalized, pred_v)
        return pred_x_0, pred_eps, pred_v

    @torch.no_grad()
    def sample_once(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: float,
        t_prev: float,
        cond: Any = None,
        **kwargs: Any,
    ) -> SamplerResult:
        _, _, velocity = self._get_model_prediction(model, x_t, t, cond, **kwargs)
        if velocity.shape != x_t.shape:
            raise ValueError("flow velocity and state shapes differ")
        pred_x_prev = x_t - (float(t) - float(t_prev)) * velocity
        sigma = self.sigma_min + (1.0 - self.sigma_min) * float(t)
        # The official sampler reports a clean estimate for diagnostics.  It
        # is not used to advance the Euler state.
        pred_x_0 = (1.0 - self.sigma_min) * x_t - sigma * velocity
        return SamplerResult(pred_x_prev=pred_x_prev, pred_x_0=pred_x_0)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        noise: torch.Tensor,
        cond: Any = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        verbose: bool = False,
        **kwargs: Any,
    ) -> SamplerResult:
        del verbose  # Kept for drop-in compatibility; no progress UI needed.
        kwargs.pop("tqdm_desc", None)
        if not torch.is_tensor(noise):
            noise = torch.as_tensor(noise)
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be positive")
        sequence = torch.linspace(
            1.0, 0.0, steps + 1, device=noise.device, dtype=torch.float64
        )
        scale = float(rescale_t)
        if scale <= 0.0 or not math.isfinite(scale):
            raise ValueError("rescale_t must be finite and positive")
        if scale != 1.0:
            sequence = scale * sequence / (1.0 + (scale - 1.0) * sequence)
        state = noise
        states: list[torch.Tensor] = []
        clean: list[torch.Tensor] = []
        for index in range(steps):
            t = float(sequence[index])
            t_prev = float(sequence[index + 1])
            result = self.sample_once(model, state, t, t_prev, cond, **kwargs)
            state = result["pred_x_prev"]
            states.append(state)
            clean.append(result["pred_x_0"])
        return SamplerResult(samples=state, pred_x_t=states, pred_x_0=clean)


class FlowEulerCfgSampler(FlowEulerSampler):
    """Classifier-free guidance facade compatible with TRELLIS snippets."""

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        noise: torch.Tensor,
        cond: Any,
        neg_cond: Any,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        verbose: bool = False,
        **kwargs: Any,
    ) -> SamplerResult:
        del verbose
        kwargs.pop("tqdm_desc", None)
        kwargs.pop("guidance_interval", None)
        if not torch.is_tensor(noise):
            noise = torch.as_tensor(noise)
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be positive")
        sequence = torch.linspace(
            1.0, 0.0, steps + 1, device=noise.device, dtype=torch.float64
        )
        scale = float(rescale_t)
        if scale <= 0.0 or not math.isfinite(scale):
            raise ValueError("rescale_t must be finite and positive")
        if scale != 1.0:
            sequence = scale * sequence / (1.0 + (scale - 1.0) * sequence)
        state = noise
        states: list[torch.Tensor] = []
        clean: list[torch.Tensor] = []
        for index in range(steps):
            t = float(sequence[index])
            t_prev = float(sequence[index + 1])
            time = torch.full(
                (int(state.shape[0]),),
                t * 1000.0,
                device=state.device,
                dtype=torch.float32,
            )
            x_current = state
            pos = _call_flow(model, x_current, time, cond, kwargs)
            neg = _call_flow(model, x_current, time, neg_cond, kwargs)
            velocity = neg + float(guidance_strength) * (pos - neg)
            state = x_current - (t - t_prev) * velocity
            states.append(state)
            sigma = self.sigma_min + (1.0 - self.sigma_min) * t
            clean.append((1.0 - self.sigma_min) * x_current - sigma * velocity)
        return SamplerResult(samples=state, pred_x_t=states, pred_x_0=clean)


class FlowEulerGuidanceIntervalSampler(FlowEulerCfgSampler):
    """CFG facade accepting (and currently ignoring) a guidance interval.

    The new stage-1 evaluator uses guidance over the complete ODE interval;
    retaining the class name keeps old callers import-compatible.
    """

    pass


sample_euler = euler_sample
sample_flow_euler = euler_sample


__all__ = [
    "DEFAULT_SIGMA_MIN",
    "DEFAULT_SOURCE_RHO",
    "FlowMatchingPair",
    "FlowEulerSampler",
    "FlowEulerCfgSampler",
    "FlowEulerGuidanceIntervalSampler",
    "GridConditionedFlow",
    "GridFeatureFlowWrapper",
    "LATENT_CHANNELS",
    "LATENT_RESOLUTION",
    "PartialConditionedFlow",
    "PCOSSoftBiasedCrossAttention",
    "SS_FEATURE_DIM",
    "SS_INPUT_CHANNELS",
    "SS_RESOLUTION",
    "SS_VOXEL_RESOLUTION",
    "SamplerResult",
    "SIGMA_MIN",
    "SOURCE_RHO",
    "Stage1Components",
    "VOXEL_RESOLUTION",
    "build_flow_matching_pair",
    "build_source",
    "compose_source",
    "decode_occupancy",
    "decode_ss",
    "decode_structure",
    "encode_occupancy",
    "encode_ss",
    "encode_structure",
    "enable_pcos_soft_attention_bias",
    "euler_sample",
    "flow_matching_pair",
    "flow_matching_source",
    "forward_with_pcos_soft_attention_bias",
    "flow_matching",
    "load_ss_decoder",
    "load_ss_encoder",
    "load_structure_decoder",
    "load_structure_encoder",
    "load_stage1_components",
    "load_trellis_component",
    "make_flow_matching_pair",
    "make_partial_source",
    "make_source",
    "points_to_occupancy",
    "prepare_flow_matching",
    "sample_euler",
    "sample_flow_euler",
    "source_from_partial",
]
