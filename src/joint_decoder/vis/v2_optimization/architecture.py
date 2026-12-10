"""Small, zero-initialized part-only adaptations of the v2 autoencoder.

Load the original checkpoint strictly *before* configuring a new experiment::

    model = PartAutoEncoder(config, num_inputs=config.num_points)
    model.load_state_dict(payload["model"], strict=True)
    configure_model(model, "local")
    optimizer = AdamW(model.parameters(), ...)

To restore an experimental checkpoint, configure its variant first, then load
its state_dict strictly. Construct the optimizer after configuration. Existing
Adam state can be reused for the original parameters only; its parameter list
does not include the newly registered parameters.

``baseline`` returns the unmodified model. ``skip`` exposes pre-bottleneck
tokens to the part decoder. ``local`` adds a 16-neighbor relative-coordinate
feature to the part query features. Both gates start at zero, so the first
forward reproduces the original model for the same FPS sample. The SDF
decoder, its memory, and its FP32 math-attention derivative path are unchanged.
``wide`` keeps the original forward and lifts only the last part linear head
from 16 to 64 outputs, preserving its geometry up to small orthogonal noise.
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class LocalGeometry(nn.Module):
    """PointNet-style relative geometry, with bounded query-side memory use.

    Neighbor indices and scale are deliberately nondifferentiable. This branch
    is evaluated for part queries only; SDF coordinates never enter it. The
    caller already splits queries into query_chunk_size chunks.
    """

    def __init__(self, hidden_dim, neighbors=16, feature_dim=128):
        super().__init__()
        self.neighbors = neighbors
        self.mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                 nn.Linear(64, feature_dim), nn.GELU())
        self.projection = nn.Linear(feature_dim, hidden_dim)

    def forward(self, queries, points):
        # cdist is FP32 even under AMP; never retain its large backward graph.
        with torch.no_grad(), torch.autocast(device_type=queries.device.type, enabled=False):
            distances = torch.cdist(queries.float(), points.float())
            distance, indices = distances.topk(min(self.neighbors, points.shape[1]),
                                               largest=False, sorted=True)
            radius = distance[..., -1:].clamp_min(1e-4)
        batch_indices = torch.arange(points.shape[0], device=points.device)[:, None, None]
        neighbors = points[batch_indices, indices]
        offsets = (neighbors - queries[..., None, :]) / radius[..., None]
        features = self.mlp(offsets).amax(dim=-2)
        return self.projection(features)


def _encode_with_pre_tokens(self, pc):
    """Original encode operations, retaining only their pre-bottleneck result."""
    from torch_cluster import fps

    b, n, _ = pc.shape
    if n != self.num_inputs or n < self.num_latents:
        raise ValueError(f"expected {self.num_inputs} surface points, at least {self.num_latents}")
    batch = torch.arange(b, device=pc.device).repeat_interleave(n)
    ids = fps(pc.reshape(-1, 3), batch, ratio=self.num_latents / n)
    sampled = pc.reshape(-1, 3)[ids].reshape(b, self.num_latents, 3)
    x = self.point_embed(sampled)
    context = self.point_embed(pc)
    attn, ff = self.cross_attend_blocks
    x = x + self._run(lambda q, c: attn(q, context=c), x, context)
    x = x + self._run(ff, x)
    return self.bottleneck.pre(x), x


def _decode_parts_local(self, x, queries, points):
    features = self.part_decoder_cross_attn(self.point_embed(queries), context=x)
    features = features + self.experiment_local_gate * self.experiment_local(queries, points)
    return F.normalize(self.part_to_outputs(features).float(), dim=-1, eps=1e-6)


def _adapted_forward(self, batch):
    points = batch["points"]
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be [N,3] local XYZ")
    if self.experiment_variant == "skip":
        bottleneck, pre_tokens = _encode_with_pre_tokens(self, points[None])
    else:
        bottleneck = self.encode(points[None])
    x = self.learn(bottleneck["x"])
    part_queries = batch.get("part_queries", points)[None]
    if self.experiment_variant == "skip":
        part_x = x + self.experiment_skip_gate * self.experiment_skip_norm(pre_tokens)
        embeddings = [self._run(self.decode_parts, part_x, q)
                      for q in part_queries.split(self.query_chunk_size, dim=1)]
    else:
        # Pass points explicitly: checkpoint recomputation must not use a
        # mutable per-forward cache or a closure over another batch's points.
        embeddings = [self._run(self._decode_parts_local, x, q, points[None])
                      for q in part_queries.split(self.query_chunk_size, dim=1)]
    result = {"part_embeddings": torch.cat(embeddings, dim=1)[0], **bottleneck}
    if "sdf_queries" in batch:
        queries = batch["sdf_queries"][None].detach().requires_grad_(True)
        chunks = [self._run(self._sdf_with_gradient, x, q)
                  for q in queries.split(self.query_chunk_size, dim=1)]
        result["o"] = torch.cat([o for o, _ in chunks], dim=1)[0]
        result["sdf_gradient"] = torch.cat([g for _, g in chunks], dim=1)[0]
    return result


def configure_model(model, variant="baseline"):
    """Configure a freshly constructed v2 model and return that same object.

    At hidden_dim=1024, skip adds 2,049 parameters, local adds 140,673, and
    wide adds 49,200 by replacing the last part linear layer.
    Configuration is idempotent for the same variant; variant changes require
    a fresh model, to prevent accidental parameter/checkpoint contamination.
    New parameters follow the existing model's device and parameter dtype.
    """
    if variant not in {"baseline", "skip", "local", "wide"}:
        raise ValueError(f"unknown architecture variant: {variant!r}")
    configured = getattr(model, "experiment_variant", None)
    if configured is not None:
        if configured != variant:
            raise ValueError(f"model is already configured as {configured!r}; construct a fresh model")
        return model
    if variant == "baseline":
        return model
    parameter = next(model.parameters())
    hidden_dim = model.point_embed.mlp.out_features
    if variant == "wide":
        _configure_wide(model)
        model.experiment_variant = variant
        return model
    if variant == "skip":
        model.experiment_skip_norm = nn.LayerNorm(hidden_dim).to(parameter)
        model.experiment_skip_gate = nn.Parameter(parameter.new_zeros(()))
    else:
        model.experiment_local = LocalGeometry(hidden_dim).to(parameter)
        model.experiment_local_gate = nn.Parameter(parameter.new_zeros(()))
        model._decode_parts_local = MethodType(_decode_parts_local, model)
    model.experiment_variant = variant
    model.forward = MethodType(_adapted_forward, model)
    return model


def _configure_wide(model):
    old = model.part_to_outputs[-1]
    if not isinstance(old, nn.Linear) or old.out_features != 16:
        raise ValueError('wide requires an original 16-dimensional part linear head')
    # All random numbers are from an independent, fixed CPU generator. QR in
    # float64 avoids a measurable cosine change from a non-orthogonal basis.
    generator = torch.Generator(device='cpu').manual_seed(271828)
    basis, triangular = torch.linalg.qr(torch.randn(64, 16, dtype=torch.float64, generator=generator))
    basis = basis * torch.diag(triangular).sign()[None]
    noise = torch.randn(64, old.in_features, dtype=torch.float64, generator=generator)
    noise = noise - basis @ (basis.T @ noise)
    noise = noise * (5e-4 / noise.std(unbiased=False))
    # Suppress Linear's unused default initialization RNG consumption as well.
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(old.in_features, 64, bias=old.bias is not None,
                         device='cpu', dtype=old.weight.dtype).to(old.weight)
    basis = basis.to(old.weight)
    with torch.no_grad():
        head.weight.copy_(basis @ old.weight + noise.to(old.weight))
        if old.bias is not None:
            head.bias.copy_(basis @ old.bias)
    model.part_to_outputs[-1] = head
    model.register_buffer('experiment_wide_basis', basis)


def experiment_parameters(model):
    """Named new parameters, for optional optimizer groups and gate logging."""
    return [(name, parameter) for name, parameter in model.named_parameters()
            if name.startswith("experiment_")]


def get_experiment_config(model):
    """Save this metadata beside model.state_dict() in an experiment checkpoint.

    Restore with configure_model(model, saved_config["variant"]) before a
    strict state_dict load. This configuration never relies on pickled bound
    Python methods; constructing/configuring the model installs them again.
    """
    variant = getattr(model, "experiment_variant", "baseline")
    config = {"variant": variant, "version": 1}
    if variant == "local":
        config.update(neighbors=model.experiment_local.neighbors,
                      feature_dim=model.experiment_local.projection.in_features)
    elif variant == 'wide':
        config.update(output_dim=64, original_output_dim=16,
                      init='fixed orthonormal lift plus orthogonal-complement weight noise',
                      init_seed=271828, orthogonal_noise_std=5e-4,
                      bias_init='exact orthonormal lift; no noise')
    return config
