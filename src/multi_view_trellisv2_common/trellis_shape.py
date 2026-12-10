"""Frozen official shape VAE and exact surface/decoder-feature correspondence."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


def mesh_to_dual_grid(vertices, faces, resolution):
    """CPU-only voxelization, also usable in data-loader workers."""
    from multi_view_trellisv2_stage2.shape_cache import import_ovoxel_for_conversion

    return import_ovoxel_for_conversion().convert.mesh_to_flexible_dual_grid(
        vertices=torch.as_tensor(vertices, dtype=torch.float32, device="cpu").contiguous(),
        faces=torch.as_tensor(faces, dtype=torch.int32, device="cpu").contiguous(),
        grid_size=resolution,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )


def ancestor_indices(fine_coords, coarse_coords, factor, resolution):
    """Locate exact decoder ancestors; never floor displaced mesh vertices."""
    coarse = coarse_coords[:, -3:].long()
    query = fine_coords[:, -3:].long() // factor
    code = lambda x: (x[:, 0] * resolution + x[:, 1]) * resolution + x[:, 2]
    keys, order = torch.sort(code(coarse))
    q = code(query)
    where = torch.searchsorted(keys, q)
    if (
        not len(keys)
        or bool((where >= len(keys)).any())
        or not torch.equal(keys[where], q)
    ):
        raise RuntimeError("decoder subdivision lost an ancestor coordinate")
    return order[where]


@dataclass
class DecodedShape:
    vertices: torch.Tensor
    faces: torch.Tensor
    latent_coords: torch.Tensor
    latent_feats: torch.Tensor
    levels: dict
    ancestors: dict
    resolution: int

    def vertex_features(self, indices):
        return torch.cat(
            [
                self.levels[level][1][self.ancestors[level][indices]].float()
                for level in (2, 3, 4)
            ],
            dim=-1,
        )

    def surface_features(self, face_ids, barycentric):
        ids = self.faces[face_ids].long()
        return (
            self.vertex_features(ids.reshape(-1)).reshape(len(ids), 3, -1)
            * barycentric[..., None]
        ).sum(1)

    def memory(self, max_tokens):
        result = []
        for level in (1, 2):
            coords, feats = self.levels[level]
            indices = torch.linspace(
                0, len(coords) - 1, min(max_tokens, len(coords)), device=coords.device
            ).long()
            resolution = self.resolution // 16 * 2**level
            result.append(
                (
                    feats[indices].float(),
                    (coords[indices, -3:].float() + 0.5) / resolution - 0.5,
                )
            )
        return result

    def sample_surface(self, count, seed):
        tri = self.vertices[self.faces.long()]
        normal = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        area = normal.norm(dim=-1)
        if not len(area) or not bool((area > 0).any()):
            raise RuntimeError("frozen shape decoder produced no nondegenerate surface")
        generator = torch.Generator(device=area.device).manual_seed(seed)
        ids = torch.multinomial(area, count, replacement=True, generator=generator)
        uv = torch.rand((count, 2), device=area.device, generator=generator)
        r = uv[:, 0].sqrt()
        bary = torch.stack((1 - r, r * (1 - uv[:, 1]), r * uv[:, 1]), -1)
        points = (tri[ids] * bary[..., None]).sum(1)
        return (
            points,
            self.surface_features(ids, bary),
            F.normalize(normal[ids], dim=-1),
            ids,
            bary,
        )


class FrozenShapeVAE:
    """Kept outside the trainable Module/DDP tree and all run checkpoints."""

    def __init__(self, config, device):
        from multi_view_trellisv2_stage1.trellis import load_trellis_component
        from multi_view_trellisv2_stage2.trellis import configure_sparse_backends
        from multi_view_trellisv2_stage2.shape_cache import import_ovoxel_for_conversion

        configure_sparse_backends(config)
        self.ovoxel = import_ovoxel_for_conversion()
        self.config, self.device = config, torch.device(device)
        self.encoder = load_trellis_component(
            config.paths.shape_encoder,
            trellis_root=config.paths.trellis_root,
            device=device,
            use_fp16=False,
        )
        self.decoder = load_trellis_component(
            config.paths.shape_decoder,
            trellis_root=config.paths.trellis_root,
            device=device,
            use_fp16=False,
        )
        self.resolution = int(config.data.shape_resolution)
        self.decoder.set_resolution(self.resolution)
        for model in (self.encoder, self.decoder):
            model.requires_grad_(False).eval()
        self._captured = {}
        self._handles = []
        for i in (1, 2, 3):
            self._handles.append(
                self.decoder.blocks[i][-1].register_forward_pre_hook(self._capture(i))
            )
        self._handles.append(
            self.decoder.output_layer.register_forward_pre_hook(self._capture(4))
        )

    def _capture(self, level):
        def hook(module, args):
            self._captured[level] = (args[0].coords.detach(), args[0].feats.detach())

        return hook

    @torch.no_grad()
    def encode_mesh(self, vertices, faces, *, dual_grid=None):
        from trellis2.modules import sparse as sp

        coords, dual, intersected = (
            mesh_to_dual_grid(vertices, faces, self.resolution)
            if dual_grid is None else dual_grid
        )
        dual = (dual * self.resolution - coords).clamp(0, 1)
        coords4 = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=-1).to(
            self.device, dtype=torch.int32
        )
        vertex = sp.SparseTensor(feats=dual.to(self.device).float(), coords=coords4)
        z = self.encoder(
            vertex,
            vertex.replace(intersected.to(self.device).bool()),
            sample_posterior=False,
        )
        # Remove encoder subdivision caches. Decoder support must come from
        # its own predictions, including when z originated in a GT mesh.
        return sp.SparseTensor(
            feats=z.feats.detach().float(), coords=z.coords.detach().clone()
        )

    @torch.no_grad()
    def decode_latent(self, latent):
        from trellis2.modules import sparse as sp

        if (
            latent.coords.ndim != 2
            or latent.coords.shape[1] != 4
            or not len(latent.coords)
        ):
            raise ValueError("decode_latent requires nonempty [N,4] sparse coordinates")
        if bool((latent.coords[:, 0] != 0).any()):
            raise ValueError(
                "FDG mesh conversion accepts one object at a time (batch index zero)"
            )
        self.decoder.eval()
        x = sp.SparseTensor(feats=latent.feats.float(), coords=latent.coords.clone())
        self._captured.clear()
        try:
            meshes = self.decoder(x)
            levels = dict(self._captured)
        finally:
            self._captured.clear()
        mesh = meshes[0]
        if len(mesh.vertices) != len(levels[4][0]):
            raise RuntimeError("mesh conversion changed the vertex-to-cell mapping")
        ancestors = {4: torch.arange(len(mesh.vertices), device=self.device)}
        for level in (2, 3):
            factor = 2 ** (4 - level)
            ancestors[level] = ancestor_indices(
                levels[4][0], levels[level][0], factor, self.resolution // factor
            )
        return DecodedShape(
            mesh.vertices,
            mesh.faces,
            x.coords[:, 1:],
            x.feats,
            levels,
            ancestors,
            self.resolution,
        )

    def encode_decode(self, vertices, faces, *, dual_grid=None):
        return self.decode_latent(self.encode_mesh(vertices, faces, dual_grid=dual_grid))
