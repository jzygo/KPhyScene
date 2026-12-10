"""Differentiable gap and surface supervision for the frozen shape VAE.

Gap targets are GT-free cells close to two distinct rigid parts, excluding
one layer of GT surface cells. No connected-component count or hard mesh
extraction participates in the gradient. Decoder weights stay frozen.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

@dataclass
class GeometryTarget:
    resolution: int
    keys: torch.Tensor
    vertices: torch.Tensor
    intersected: torch.Tensor
    gap_bits: torch.Tensor  # Empty when this source has no supported gap supervision.
    gap_cells: int
    subdivision_keys: tuple[torch.Tensor, ...] | None = None

    def to(self, device):
        if self.subdivision_keys is None:
            R = self.resolution
            key = self.keys.cpu().numpy()
            xyz = np.stack([key // (R*R), (key // R) % R, key % R], axis=1)
            children = []
            for level in range(4):
                child_R = (R // 16) * (2 ** (level + 1))
                c = xyz // (R // child_R)
                children.append(torch.from_numpy(np.unique((c[:,0]*child_R+c[:,1])*child_R+c[:,2])).long())
            self.subdivision_keys = tuple(children)
        return GeometryTarget(self.resolution,self.keys.to(device),self.vertices.to(device),
                              self.intersected.to(device),self.gap_bits.to(device),self.gap_cells,
                              tuple(k.to(device) for k in self.subdivision_keys))

def gap_enabled(config, sample=None):
    supported = sample is None or getattr(sample, "subset", None) == "art"
    return float(config.model.gap_loss_weight) > 0 and supported

def enabled(config, sample=None):
    return gap_enabled(config, sample) or float(config.model.surface_loss_weight) > 0


def _voxelize(o_voxel, vertices, faces, resolution):
    return o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices=torch.from_numpy(vertices).float().contiguous(),
        faces=torch.from_numpy(faces).int().contiguous(),
        grid_size=resolution,
        aabb=[[-0.5] * 3, [0.5] * 3],
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1.0e-2,
        timing=False,
    )


@torch.no_grad()
def build_geometry_target(sample, obj, config, *, surface_data=None):
    """Build surface and gap labels in the Stage1 local cube."""
    from .shape_cache import import_ovoxel_for_conversion
    from .coordinates import EmptyGeometryError, clip_mesh_to_cube, local_mesh_for_shape_encoder, mesh_vertices_local

    resolution = int(config.data.shape_resolution)
    if surface_data is None:
        vertices, faces, _ = local_mesh_for_shape_encoder(sample, obj, epsilon=config.data.mesh_clip_epsilon)
        cells, dual, edges = _voxelize(import_ovoxel_for_conversion(), vertices, faces, resolution)
        dual = (dual * resolution - cells).clamp(0, 1)
    else:
        cells, dual, edges = surface_data
    coords = cells.detach().cpu().numpy().astype(np.int64)
    keys = (coords[:, 0] * resolution + coords[:, 1]) * resolution + coords[:, 2]
    order = np.argsort(keys)
    target = GeometryTarget(
        resolution, torch.from_numpy(keys[order].copy()).long(),
        dual.detach().cpu()[order].float(), edges.detach().cpu()[order].bool(),
        torch.empty(0, dtype=torch.uint8), 0,
    )
    if not gap_enabled(config, sample):
        return target

    from multi_view_trellisv2_common.art import load_object_rigid_faces

    labelled_faces = load_object_rigid_faces(getattr(obj, "record", {}))
    if labelled_faces is None:
        return target
    source_faces, face_parts = labelled_faces

    parts = np.unique(face_parts)
    if len(parts) < 2:
        return target
    vertices, faces, mesh_path = mesh_vertices_local(sample, obj)
    if not np.array_equal(faces, source_faces):
        raise ValueError(f"ART mesh faces do not match gap supervision labels: {mesh_path}")

    from scipy.ndimage import binary_dilation, generate_binary_structure

    o_voxel = import_ovoxel_for_conversion()
    near_count = np.zeros((resolution,) * 3, np.uint8)
    structure = generate_binary_structure(3, 1)
    radius = int(config.model.gap_band_voxels)
    voxelized_parts = 0
    for part in parts:
        try:
            clipped_vertices, clipped_faces = clip_mesh_to_cube(
                vertices, faces[face_parts == part], bound=0.5, epsilon=config.data.mesh_clip_epsilon,
            )
        except EmptyGeometryError:
            continue
        part_cells, _, _ = _voxelize(o_voxel, clipped_vertices, clipped_faces, resolution)
        if not len(part_cells):
            continue
        voxelized_parts += 1
        part_coords = part_cells.cpu().numpy().astype(np.int64)
        lower = np.maximum(part_coords.min(0) - radius, 0)
        upper = np.minimum(part_coords.max(0) + radius + 1, resolution)
        mask = np.zeros(tuple(upper - lower), bool)
        mask[tuple((part_coords - lower).T)] = True
        near = binary_dilation(mask, structure=structure, iterations=radius)
        region = near_count[tuple(slice(start, end) for start, end in zip(lower, upper))]
        region += near & (region < 2)
    if voxelized_parts < 2:
        return target
    union = np.zeros_like(near_count, dtype=bool)
    union[tuple(coords.T)] = True
    guard = binary_dilation(union, structure=structure, iterations=int(config.model.gap_surface_guard_voxels))
    gap = (near_count >= 2) & ~guard
    target.gap_bits = torch.from_numpy(np.packbits(gap.reshape(-1), bitorder="little"))
    target.gap_cells = int(gap.sum())
    return target

def configure_geometry_decoder(decoder,*,checkpoint=True):
    decoder.requires_grad_(False).eval()
    if checkpoint:
        for block in decoder.modules():
            if hasattr(block,'use_checkpoint'):block.use_checkpoint=True
    return decoder

def decode_fields(decoder,latent,*,return_subs=False):
    """Return differentiable pre-threshold fields, preserving inference support.

    Discrete subdivision selects the active domain as in inference; gradients
    reach the latent through all retained field values, not through indices.
    """
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    return SparseUnetVaeDecoder.forward(decoder,latent,return_subs=return_subs)

def field_losses(fields,decoder,target,*,max_cells=131072,subdivision_logits=None):
    R=target.resolution;c=fields.coords[:,1:].long();key=(c[:,0]*R+c[:,1])*R+c[:,2]
    idx=torch.searchsorted(target.keys,key);safe=idx.clamp_max(len(target.keys)-1);valid=(idx<len(target.keys))&(target.keys[safe]==key)
    # Keep every rare gap cell; subsample the much larger ordinary surface.
    if target.gap_bits.numel():
        gap=((target.gap_bits[key//8].long()>>(key%8))&1).bool()
        gi=torch.nonzero(gap,as_tuple=False).flatten()
    else:
        gi=key.new_empty(0)
    si=torch.nonzero(valid,as_tuple=False).flatten()
    if max_cells>0 and len(si)>max_cells:
        si=si[torch.linspace(0,len(si)-1,max_cells,device=c.device).round().long()]
    zero=fields.feats.sum()*0
    logits=fields.feats[...,3:6].float()
    gap_loss=F.softplus(logits[gi]).mean() if len(gi) else zero
    if len(si):
        gt_edges=target.intersected[safe[si]];pred=logits[si];positive=gt_edges;negative=~positive
        pos=F.softplus(-pred[positive]).mean() if bool(positive.any()) else zero
        neg=F.softplus(pred[negative]).mean() if bool(negative.any()) else zero
        edge=.5*(pos+neg)
        pred_vertices=(1+2*decoder.voxel_margin)*fields.feats[si,:3].float().sigmoid()-decoder.voxel_margin
        vertex=F.smooth_l1_loss(pred_vertices,target.vertices[safe[si]],beta=.1)
    else:edge=vertex=zero
    subdivision=zero
    if subdivision_logits is not None:
        offsets=torch.tensor([[i&1,(i>>1)&1,(i>>2)&1] for i in range(8)],device=c.device)
        terms=[]
        for level,sub in enumerate(subdivision_logits):
            child_R=(R//16)*(2**(level+1))
            children=sub.coords[:,None,1:].long()*2+offsets[None]
            child_keys=(children[...,0]*child_R+children[...,1])*child_R+children[...,2]
            gt=target.subdivision_keys[level];index=torch.searchsorted(gt,child_keys);saf=index.clamp_max(len(gt)-1)
            truth=(index<len(gt))&(gt[saf]==child_keys);logit=sub.feats.float()
            pos=F.softplus(-logit[truth]).mean() if bool(truth.any()) else zero
            neg=F.softplus(logit[~truth]).mean() if bool((~truth).any()) else zero
            terms.append(.5*(pos+neg))
        subdivision=torch.stack(terms).mean() if terms else zero
    surface=edge+vertex+.25*subdivision
    return {'gap':gap_loss,'surface':surface,'surface_edges':edge,'surface_vertices':vertex,'surface_subdivision':subdivision,
            'gap_active_cells':len(gi),'surface_active_cells':len(si),'output_cells':len(c)}

def geometry_losses(model,decoder,prepared,prediction,target):
    """One velocity evaluation gives x0; the decoder remains in autograd."""
    t=prepared.timestep.to(prediction).reshape(-1)[0]
    sigma=model.sigma_min+(1-model.sigma_min)*t
    clean=(1-model.sigma_min)*prepared.x_t.feats-sigma*prediction
    latent=model.denormalize_sparse(prepared.x_t.replace(clean))
    fields,subs=decode_fields(decoder,latent,return_subs=True)
    losses=field_losses(fields,decoder,target,max_cells=int(model.config.model.geometry_max_cells),subdivision_logits=subs)
    weight=(1-t).square()
    losses['total']=weight*(model.config.model.gap_loss_weight*losses['gap']+model.config.model.surface_loss_weight*losses['surface'])
    return losses
