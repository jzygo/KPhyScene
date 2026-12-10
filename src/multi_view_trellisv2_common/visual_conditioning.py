"""Frozen multiview DINO tokens and object-local Pluecker rays."""
from __future__ import annotations
import torch
import torch.nn.functional as F


class FrozenObjectVision:
    def __init__(self, model_path, device, *, pool_size=8, chunk_size=2):
        from depth_to_translation.vision import FrozenDINOv3Encoder

        self.encoder = FrozenDINOv3Encoder(model_path, device, parameter_dtype="bf16")
        self.device, self.pool_size, self.chunk_size = (
            torch.device(device),
            pool_size,
            chunk_size,
        )

    @torch.no_grad()
    def __call__(self, images, intrinsics, local_from_cameras):
        tokens = []
        start = 0
        while start < len(images):
            size = min(self.chunk_size, len(images) - start)
            # Keep reference-size tails: intermediate BF16 batch sizes can
            # select GEMM kernels with different rounding.
            if self.chunk_size >= 8 and size < self.chunk_size:
                size = 8 if size >= 8 else min(2, size)
            chunk = images[start : start + size]
            start += size
            maps, _ = self.encoder.trellis_tokens(chunk.to(self.device))
            pooled = F.adaptive_avg_pool2d(
                maps.permute(0, 3, 1, 2).float(), (self.pool_size, self.pool_size)
            )
            tokens.append(
                pooled.permute(0, 2, 3, 1)
                .reshape(len(chunk), -1, maps.shape[-1])
                .clone()
            )
        tokens = torch.cat(tokens)
        k = intrinsics.to(self.device).float()
        poses = local_from_cameras.to(self.device).float()
        axis = (
            (torch.arange(self.pool_size, device=self.device) + 0.5)
            * images.shape[-1]
            / self.pool_size
        )
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3)
        camera_directions = torch.einsum("vij,pj->vpi", torch.linalg.inv(k), pixels)
        direction = F.normalize(
            torch.einsum("vij,vpj->vpi", poses[:, :3, :3], camera_directions), dim=-1
        )
        origin = poses[:, :3, 3, None].transpose(1, 2).expand_as(direction)
        rays = torch.cat((torch.cross(origin, direction, dim=-1), direction), dim=-1)
        return tokens.reshape(-1, tokens.shape[-1]).clone(), rays.reshape(-1, 6).clone()
