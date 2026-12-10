"""Frozen v3 surface features and embeddings for the unchanged PAT decoder."""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .part_segmentation_v3 import CONTRACT
from .part_segmentation_v3.config import Config
from .part_segmentation_v3.geometry import prepare_geometry
from .part_segmentation_v3.model import PartSegmentationModel
from .part_segmentation_v3.queries import prepare_query_geometry
from .part_segmentation_v3.sampling import sample_reference_cloud


GEOMETRY_KEYS = (
    "points", "normals", "curvature", "anchor_indices", "pool_indices", "pool_distances",
    "graph_indices", "graph_distances", "query_points", "query_normals", "query_curvature",
    "dense_indices", "dense_distances",
)
DEFAULT_INFERENCE_WELD_TOLERANCE = 1e-6


def load_encoder_checkpoint(path):
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if payload.get("contract") != CONTRACT:
        raise ValueError(f"Expected a v3 embedding checkpoint: {path}")
    return payload


def encoder_config(values):
    """Restore the checkpoint's actual geometry and architecture, including defaults."""
    config = Config()
    for section, options in values.items():
        if not hasattr(config, section):
            raise ValueError(f"Unknown v3 checkpoint section: {section}")
        for key, value in options.items():
            if not hasattr(getattr(config, section), key):
                raise ValueError(f"Unknown v3 checkpoint option: {section}.{key}")
            setattr(getattr(config, section), key, value)
    config.validate()
    if config.model.output_resolution != "dense":
        raise ValueError("Particulate requires the v3 dense feature branch")
    return config


def prepare_v3_geometry(vertices, faces, query_points, query_faces, config, pat_graph_config=None,
                        *, weld_tolerance=DEFAULT_INFERENCE_WELD_TOLERANCE):
    """Encode an independent surface cloud and prepare PAT queries in its frame.

    PAT's sharp/uniform queries only join a separate surface query graph. Their
    count is independent of the v3 point budget. No labels enter either graph.
    Inference uses 1e-6 vertex welding by default for all three surface graphs.
    Training callers explicitly pass their configured tolerance.
    """
    data_config = replace(config.data, weld_tolerance=float(weld_tolerance))
    local_vertices, local_queries, points, point_faces = sample_reference_cloud(
        vertices, faces, query_points, data_config)
    geometry = prepare_geometry(local_vertices, faces, points, point_faces, data_config, config.model,
                                with_dense=False)
    geometry["points"] = points
    reference = dict(geometry, point_face_indices=point_faces)
    queries = prepare_query_geometry(local_vertices, faces, reference, local_queries, query_faces,
                                     data_config, config.model)
    geometry.update({f"query_{key}": queries[key] for key in ("points", "normals", "curvature")})
    geometry.update({key: queries[key] for key in ("dense_indices", "dense_distances")})
    output = {key: torch.as_tensor(geometry[key], dtype=torch.long if key.endswith("indices")
                                  else torch.float32) for key in GEOMETRY_KEYS}
    if pat_graph_config:
        from .pat_graph.geometry import prepare_pat_graph
        reference["query_normals"] = queries["normals"]
        graph = prepare_pat_graph(local_vertices, faces, reference, local_queries, query_faces,
                                  pat_graph_config, data_config.weld_tolerance)
        return output, graph
    return output


class V3Encoder(PartSegmentationModel):
    """Concatenate frozen dense features and normalized part embeddings."""

    def __init__(self, config, state=None):
        super().__init__(config)
        if state is not None:
            self.load_state_dict(state, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Keep the complete pretrained v3 in eval mode when the parent trains.
        return super().train(False)

    @torch.no_grad()
    def encode_context(self, batch):
        x, _, _, anchor_geometry = self._encode(batch)
        return dict(anchor_features=x, anchor_geometry=anchor_geometry)

    @torch.no_grad()
    def query_features(self, context, query):
        """Reuse context and return [dense features, unit part embeddings]."""
        x = context["anchor_features"]
        global_feature = self.global_to_dense(x.mean(0))[None]
        outputs = []
        for start in range(0, len(query["points"]), self.config.query_chunk_size):
            stop = start + self.config.query_chunk_size
            geometry = tuple(query[key][start:stop] for key in ("points", "normals", "curvature"))
            tokens = self._run(self.initial_token, *geometry)
            indices = query["dense_indices"][start:stop]
            local = self._run(self.dense, tokens, x, geometry, context["anchor_geometry"],
                              indices, query["dense_distances"][start:stop])
            missing = (indices < 0).all(-1)
            local = local + missing[:, None] * global_feature
            features = self._run(self.dense_fusion, torch.cat((tokens, local), -1))
            embeddings = F.normalize(self.embedding(features).float(), dim=-1, eps=1e-6)
            outputs.append(torch.cat((features, embeddings), dim=-1))
        return torch.cat(outputs)

    def forward(self, batch, num_queries=None):
        query = {key: batch[f"query_{key}"] for key in ("points", "normals", "curvature")}
        query.update({key: batch[key] for key in ("dense_indices", "dense_distances")})
        if num_queries is not None and len(query["points"]) != num_queries:
            raise ValueError("PAT points and v3 surface queries must have the same length")
        return self.query_features(self.encode_context(batch), query)


class NewParticulate(nn.Module):
    def __init__(self, decoder, config, encoder_state=None, pat_graph_config=None):
        super().__init__()
        self.v3_config = config
        self.encoder = V3Encoder(config.model, encoder_state)
        adapter_input_dim = config.model.feature_dim + config.model.embedding_dim
        self.feature_adapter = nn.Sequential(
            nn.LayerNorm(adapter_input_dim),
            nn.Linear(adapter_input_dim, decoder.feat_proj.in_features),
        )
        self.decoder = decoder
        self.pat_graph_config = pat_graph_config
        if pat_graph_config:
            # Attach after all old modules initialize. Disabled runs consume
            # exactly the same RNG and retain exactly the old state_dict keys.
            decoder.enable_pat_graph(pat_graph_config)

    def encode(self, v3_geometry, num_queries=None):
        features = [self.encoder({key: value[index] for key, value in v3_geometry.items()}, num_queries)
                    for index in range(v3_geometry["points"].shape[0])]
        return self.feature_adapter(torch.stack(features))

    def forward(self, xyz, v3_geometry, **kwargs):
        return self.decoder(xyz=xyz, feats=self.encode(v3_geometry, xyz.shape[1]), **kwargs)

    @torch.no_grad()
    def infer(self, xyz, v3_geometry, **kwargs):
        return self.decoder.infer(xyz=xyz, feats=self.encode(v3_geometry, xyz.shape[1]), **kwargs)
