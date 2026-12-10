"""Sparse geometry-weighted pooling, local anchor attention and residual unpool."""
import math
import torch
from torch import nn


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def segment_softmax(logits, indices, segments, valid=None):
    """FP32 segmented softmax with zero output for empty/invalid segments."""
    values = logits.float()
    if valid is not None:
        values = values.masked_fill(~valid[:, None], -1e4)
    expanded = indices[:, None].expand_as(values)
    maximum = values.new_full((segments, values.shape[-1]), -torch.inf)
    maximum.scatter_reduce_(0, expanded, values, reduce="amax", include_self=True)
    weights = (values-maximum[indices]).exp()
    if valid is not None:
        weights = weights*valid[:, None]
    denominator = values.new_zeros(maximum.shape).scatter_add_(0, expanded, weights)
    return weights/denominator[indices].clamp_min(1e-12)


class PATGraphLayer(nn.Module):
    def __init__(self, point_dim, config):
        super().__init__()
        dim = config["hidden_dim"]
        self.dim, self.heads, self.chunk = dim, config["num_heads"], config["chunk_size"]
        self.point_norm = nn.LayerNorm(point_dim)
        self.point_value = mlp(point_dim+6, dim, dim)
        self.pool_score = mlp(5, 64, 1)
        self.anchor_seed = mlp(12, 128, dim)
        self.graph_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim)
        self.edge_value = mlp(12, 128, dim)
        self.edge_bias = mlp(12, 64, self.heads)
        self.graph_out = nn.Linear(dim, dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = mlp(dim, 2*dim, dim)
        self.up_norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, point_dim, bias=False)
        self.scale = nn.Parameter(torch.full((point_dim,), 1e-3))

    def _sample(self, x, geometry):
        owner = geometry["pool_owner"]
        valid = owner >= 0
        safe = owner.clamp_min(0)
        g = geometry["pool_geometry"]
        anchors = geometry["anchor_geometry"]
        count = anchors.shape[0]
        scores = []
        for start in range(0, len(x), self.chunk):
            local = g[start:start+self.chunk]
            descriptor = torch.cat((local[:, :3], local[:, 6:8]), -1)
            learned = 2*self.pool_score(descriptor).float().tanh()
            scores.append(-.5*local[:, 6:7].float().square()+learned)
        weights = segment_softmax(torch.cat(scores), safe, count, valid)
        pooled = x.new_zeros((count, self.dim), dtype=torch.float32)
        order = geometry["pool_order"]
        for start in range(0, len(x), self.chunk):
            ids = order[start:start+self.chunk]
            values = self.point_value(torch.cat((self.point_norm(x[ids]), g[ids, :6].to(x.dtype)), -1))
            pooled = pooled.index_add(0, safe[ids], values.float()*weights[ids])
        seed = self.anchor_seed(anchors)
        initial = pooled.to(seed.dtype)+seed
        normalized = self.graph_norm(initial)
        q, k, v = self.qkv(normalized).reshape(count, 3, self.heads, -1).unbind(1)
        source, target = geometry["edge_index"]
        edge = geometry["edge_geometry"]
        logits = ((q[source].float()*k[target].float()).sum(-1)
                  / math.sqrt(self.dim//self.heads)+self.edge_bias(edge).float())
        attention = segment_softmax(logits, source, count)
        values = v[target]+self.edge_value(edge).reshape(-1, self.heads, self.dim//self.heads)
        messages = (values.float()*attention[:, :, None]).flatten(1)
        aggregate = messages.new_zeros((count, self.dim)).index_add(0, source, messages)
        updated = initial+self.graph_out(aggregate.to(initial.dtype))
        updated = updated+self.ff(self.ff_norm(updated))
        delta = updated-initial
        outputs = []
        for start in range(0, len(x), self.chunk):
            stop = start+self.chunk
            ids = geometry["interp_indices"][start:stop]
            weights = geometry["interp_weights"][start:stop]
            local = (delta[ids.clamp_min(0)].float()*weights[:, :, None]).sum(1)
            residual = self.up(self.up_norm(local.to(delta.dtype)))
            # Mask after projection/norm too: affine normalization must never
            # create an injection on a component without an anchor.
            residual = residual*valid[start:stop, None]
            outputs.append(x[start:stop]+self.scale.to(residual.dtype)*residual)
        return torch.cat(outputs)

    def forward(self, x, geometry):
        if len(geometry) != x.shape[0]:
            raise ValueError("PAT graph geometry must have one entry per batch sample")
        return torch.stack([self._sample(points, sample) for points, sample in zip(x, geometry)])
