"""Feed frozen PartField triplane features to the PAT decoder."""

import torch
from torch import nn

from ..partfield_utils import get_partfield_model, obtain_partfield_feats


class PartFieldParticulate(nn.Module):
    v3_config = None

    def __init__(self, decoder, *, pretrained, pat_graph_config=None):
        super().__init__()
        if decoder.feat_proj.in_features != 448:
            raise ValueError("PartField requires model_input_dim=448")
        self.encoder = get_partfield_model(device="cpu", pretrained=pretrained).requires_grad_(False)
        self.decoder = decoder
        self.pat_graph_config = pat_graph_config
        if pat_graph_config:
            decoder.enable_pat_graph(pat_graph_config)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, xyz, all_points, **kwargs):
        feats = obtain_partfield_feats(self.encoder, all_points, xyz)
        return self.decoder(xyz=xyz, feats=feats, **kwargs)

    @torch.no_grad()
    def infer(self, xyz, all_points, **kwargs):
        feats = obtain_partfield_feats(self.encoder, all_points, xyz)
        return self.decoder.infer(xyz=xyz, feats=feats, **kwargs)
