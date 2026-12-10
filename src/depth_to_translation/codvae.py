"""Frozen COD-VAE ``vae_m64`` encoder/decoder adapter."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn


class CODVAEEncoder(nn.Module):
    """Expose the final 64x512 encoder block and a small decode helper.

    COD-VAE is kept outside this repository.  Importing it lazily makes the
    data/index utilities usable on CPU-only machines and keeps checkpoint
    loading out of module import time.
    """

    def __init__(self, cod_root: str | Path, checkpoint: str | Path, device: torch.device | str):
        super().__init__()
        root = Path(cod_root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"COD-VAE root does not exist: {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        # pointops is a package in COD-VAE's external directory.  Add it only
        # when it is not already importable from the conda environment.
        external = root / "external" / "pointops"
        if external.is_dir() and str(external) not in sys.path:
            sys.path.insert(0, str(external))
        # The exporter checkpoint is often used in inference environments
        # where COD-VAE's optional CUDA pointops extension was not compiled.
        # Its only encoder dependency is FPS, for which this exact-shape torch
        # fallback is sufficient (and remains differentiable-free here).
        pointops_fallback = False
        try:
            __import__("pointops_cuda")
        except ImportError:
            sys.modules["pointops_cuda"] = types.ModuleType("pointops_cuda")
            pointops_fallback = True
        from cod.models.vae.vae import CompactLatentVAE
        from pointops.functions import pointops as pointops_impl

        def _torch_fps(points: torch.Tensor, count: int) -> torch.Tensor:
            batch, number, _ = points.shape
            if number < count:
                repeats = (count + number - 1) // number
                points = points.repeat(1, repeats, 1)[:, :count]
                number = count
            chosen = torch.zeros((batch, count), dtype=torch.long, device=points.device)
            distance = torch.full((batch, number), float("inf"), device=points.device)
            for index in range(1, count):
                previous = points[torch.arange(batch, device=points.device), chosen[:, index - 1]]
                distance = torch.minimum(distance, (points - previous[:, None]).square().sum(-1))
                chosen[:, index] = distance.argmax(-1)
            return points.gather(1, chosen[..., None].expand(-1, -1, 3))

        if pointops_fallback:
            pointops_impl.fps = _torch_fps

        self.model = CompactLatentVAE(
            latent_dim=32,
            num_latent_layers=12,
            output_dim=1,
            num_latents=64,
            embed_dim=512,
            query_dim=32,
            use_learnable_pos=False,
            encoder_params={"num_patches": 512, "num_blocks": 4, "num_layers_per_block": 3},
            decoder_params={"output_resolution": 128, "output_patch_size": 8, "num_layers": 12, "num_init_layers": 1, "mlp_ratio": 2, "keep_ratio": 0.25, "num_merged_tokens": 8, "use_conv_refine": False},
        )
        payload = torch.load(str(checkpoint), map_location="cpu")
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(f"Invalid COD-VAE checkpoint: {checkpoint}")
        cleaned = {}
        for key, value in state.items():
            key = str(key)
            if key.startswith("model."):
                key = key[6:]
            cleaned[key] = value
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if missing:
            raise RuntimeError(f"COD-VAE checkpoint is missing {len(missing)} parameters (first: {missing[:3]})")
        if unexpected:
            # Extra optimizer/EMA keys are harmless and are reported for
            # provenance, rather than silently changing the loaded model.
            print(f"warning: ignored {len(unexpected)} extra COD-VAE keys", flush=True)
        self.model.to(device)
        self.model.requires_grad_(False)
        self.model.eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def encode(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("COD-VAE input must have shape [B,N,3]")
        # encode_embed is exactly the output of the final encoder cross
        # attention block (64 tokens, 512 channels), before VAE channel KL
        # compression.  That is the representation required by this task.
        return self.model.encode_embed(points.to(self.device, dtype=torch.float32))

    @torch.inference_mode()
    def decode_points(self, latents: torch.Tensor, *, grid_size: int = 32, count: int = 2048) -> torch.Tensor:
        """Decode occupancy on a regular cube and return the top points.

        COD-VAE is an occupancy autoencoder rather than a point decoder.  A
        deterministic grid query is therefore the only faithful generic
        visualisation path; training never calls this method.
        """
        if latents.ndim == 2:
            latents = latents[None]
        context, _, _, _ = self.model.decode_embed(latents.to(self.device, dtype=torch.float32))
        axis = torch.linspace(-1.0, 1.0, grid_size, device=self.device)
        mesh = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3)
        logits = self.model.decode_queries(context, mesh.expand(latents.shape[0], -1, -1))
        top = logits.topk(min(count, logits.shape[-1]), dim=-1).indices
        points = mesh.expand(latents.shape[0], -1, -1).gather(1, top[..., None].expand(-1, -1, 3))
        if points.shape[1] < count:
            points = torch.cat((points, points[:, :1].expand(-1, count - points.shape[1], -1)), dim=1)
        return points.cpu()


__all__ = ["CODVAEEncoder"]
