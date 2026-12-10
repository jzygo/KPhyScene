"""Intrinsic graph transformer with a primary dense part-embedding head."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim,hidden_dim),nn.SiLU(),nn.Linear(hidden_dim,output_dim))


class InitialToken(nn.Module):
    def __init__(self):
        super().__init__()
        self.xyz = mlp(3,64,32)
        self.normal = mlp(3,64,32)
        self.curvature = mlp(6,64,32)
        self.fusion = mlp(96,256,128)

    def forward(self, points, normals, curvature):
        return self.fusion(torch.cat([self.xyz(points),self.normal(normals),
                                      self.curvature(curvature)],dim=-1))


def edge_geometry(query, context, indices, distances):
    safe = indices.clamp_min(0)
    valid = indices >= 0
    delta = context[0][safe]-query[0][:,None]
    euclidean = delta.float().norm(dim=-1)
    geodesic = torch.where(valid,distances,torch.zeros_like(distances))
    radius = geodesic.amax(-1,keepdim=True).clamp_min(1e-6)
    normal = (query[1][:,None]*context[1][safe]).sum(-1).abs().clamp(0,1)
    curve = context[2][safe]-query[2][:,None]
    descriptor = torch.cat([delta/radius[...,None],
        (euclidean/radius)[...,None],(geodesic/radius)[...,None],
        (euclidean/geodesic.clamp_min(1e-6)).clamp_max(1)[...,None],
        (1-normal)[...,None],curve],dim=-1)
    return descriptor,valid


class GeometricAttention(nn.Module):
    """Grouped vector attention, relative geometry in both weights and values."""
    def __init__(self, query_dim, context_dim, dim, heads, chunk):
        super().__init__()
        self.heads,self.dim,self.chunk = heads,dim,chunk
        self.q = nn.Linear(query_dim,dim)
        self.k = nn.Linear(context_dim,dim)
        self.v = nn.Linear(context_dim,dim)
        self.edge = mlp(13,128,dim)
        self.multiplier = nn.Linear(dim,dim)
        self.weight = nn.Sequential(nn.Linear(dim,heads),nn.SiLU(),nn.Linear(heads,heads))
        self.out = nn.Linear(dim,dim)

    def forward(self, query, context, query_geometry, context_geometry, indices, distances):
        q,k,v = self.q(query),self.k(context),self.v(context)
        output=[]
        for start in range(0,len(query),self.chunk):
            end=start+self.chunk
            ids=indices[start:end]
            geom,valid=edge_geometry(tuple(x[start:end] for x in query_geometry),
                                      context_geometry,ids,distances[start:end])
            edge=self.edge(geom.to(q.dtype))
            keys=k[ids.clamp_min(0)]
            relation=(q[start:end,None]-keys)*torch.sigmoid(self.multiplier(edge))+edge
            logits=self.weight(relation).float().masked_fill(~valid[:,:,None],-1e4)
            weights=logits.softmax(dim=1)*valid[:,:,None]
            weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
            values=(v[ids.clamp_min(0)]+edge).reshape(len(ids),ids.shape[1],self.heads,-1)
            output.append((values*weights.to(values.dtype)[:,:,:,None]).sum(1).flatten(1))
        return self.out(torch.cat(output))


class GraphBlock(nn.Module):
    def __init__(self, config, global_attention):
        super().__init__()
        d=config.hidden_dim
        self.local_norm=nn.LayerNorm(d)
        self.local=GeometricAttention(d,d,d,config.num_heads,config.query_chunk_size)
        self.global_norm=nn.LayerNorm(d) if global_attention else None
        if global_attention:
            self.global_qkv=nn.Linear(d,3*d)
            self.global_out=nn.Linear(d,d)
        self.ff_norm=nn.LayerNorm(d)
        self.ff=mlp(d,d*4,d)
        self.heads=config.num_heads

    def forward(self,x,geometry,indices,distances,position):
        normalized=self.local_norm(x)
        x=x+self.local(normalized,normalized,geometry,geometry,indices,distances)
        if self.global_norm is not None:
            z=self.global_norm(x)+position
            q,k,v=self.global_qkv(z).reshape(len(x),3,self.heads,-1).permute(1,2,0,3).unbind(0)
            y=F.scaled_dot_product_attention(q[None],k[None],v[None])[0]
            x=x+self.global_out(y.transpose(0,1).reshape(len(x),-1))
        return x+self.ff(self.ff_norm(x))


class PartSegmentationModel(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config=config
        d=config.hidden_dim
        self.initial_token=InitialToken()
        self.pool_norm=nn.LayerNorm(128)
        self.pool=GeometricAttention(128,128,d,config.num_heads,config.query_chunk_size)
        self.pool_skip=nn.Linear(128,d)
        self.pool_ff=nn.Sequential(nn.LayerNorm(d),mlp(d,d*4,d))
        self.position=mlp(3,128,d) if config.num_layers >= config.global_every else None
        self.blocks=nn.ModuleList([GraphBlock(config,(i+1)%config.global_every==0)
                                  for i in range(config.num_layers)])
        self.final_norm=nn.LayerNorm(d)
        # Construct only the active resolution branch so every parameter is used
        # by DDP, without zero-valued links to an unused decoder.
        if config.output_resolution == "dense":
            self.dense=GeometricAttention(128,d,128,config.num_heads,config.query_chunk_size)
            self.dense_fusion=nn.Sequential(nn.LayerNorm(256),mlp(256,256,config.feature_dim))
            self.global_to_dense=nn.Linear(d,128)
        else:
            self.anchor_to_features=mlp(d,256,config.feature_dim)
        self.embedding=mlp(config.feature_dim,128,config.embedding_dim)

    def _run(self,fn,*args):
        if self.training and self.config.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _encode(self,batch):
        p,n,c=batch["points"],batch["normals"],batch["curvature"]
        if p.ndim!=2 or p.shape[-1]!=3 or n.shape!=p.shape or c.shape!=(len(p),6):
            raise ValueError("expected aligned XYZ/normals [N,3] and curvature [N,6]")
        ids=batch["anchor_indices"]
        geometry=(p,n,c)
        anchor_geometry=tuple(x[ids] for x in geometry)
        tokens=self.initial_token(p,n,c)
        normalized=self.pool_norm(tokens)
        x=self.pool_skip(tokens[ids])+self._run(self.pool,normalized[ids],normalized,
            anchor_geometry,geometry,batch["pool_indices"],batch["pool_distances"])
        x=x+self._run(self.pool_ff,x)
        position=self.position(p[ids]) if self.position is not None else None
        for block in self.blocks:
            x=self._run(block,x,anchor_geometry,batch["graph_indices"],
                        batch["graph_distances"],position)
        x=self.final_norm(x)
        return x,tokens,geometry,anchor_geometry

    def encode_anchors(self,batch,*,with_embeddings=False):
        """Final graph features and optional exact primary embeddings at anchors."""
        x,tokens,geometry,anchor_geometry=self._encode(batch)
        ids=batch["anchor_indices"]
        output={"anchor_features":x,"output_indices":ids}
        if with_embeddings:
            if self.config.output_resolution=="dense":
                # Exact dense-decoder neighborhoods at anchor locations: self,
                # followed by nearest geodesic anchors. No full dense graph needed.
                count=self.config.dense_neighbors
                near=torch.cat((torch.arange(len(ids),device=ids.device)[:,None],
                                batch["graph_indices"][:,:count-1]),1)
                distance=torch.cat((torch.zeros(len(ids),1,device=ids.device),
                                    batch["graph_distances"][:,:count-1]),1)
                local=self.dense(tokens[ids],x,anchor_geometry,anchor_geometry,near,distance)
                features=self.dense_fusion(torch.cat((tokens[ids],local),-1))
            else:
                features=self.anchor_to_features(x)
            output["part_embeddings"]=F.normalize(self.embedding(features).float(),dim=-1,eps=1e-6)
        return output

    def forward(self,batch):
        x,tokens,geometry,anchor_geometry=self._encode(batch)
        p=geometry[0]
        ids=batch["anchor_indices"]
        if self.config.output_resolution=="dense":
            local=self._run(self.dense,tokens,x,geometry,anchor_geometry,
                            batch["dense_indices"],batch["dense_distances"])
            missing=(batch["dense_indices"]<0).all(-1)
            # Keep the global path in the autograd graph even when none are missing.
            local=local+missing[:,None]*self.global_to_dense(x.mean(0))[None]
            features=self._run(self.dense_fusion,torch.cat([tokens,local],-1))
            output_indices=torch.arange(len(p),device=p.device)
        else:
            features=self.anchor_to_features(x)
            output_indices=ids
        embedding=F.normalize(self.embedding(features).float(),dim=-1,eps=1e-6)
        return {"part_embeddings":embedding,"output_indices":output_indices}
