import argparse
import os
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), 'PartField'))
from partfield.model.PVCNN.encoder_pc import sample_triplane_feat
from partfield.model_trainer_pvcnn_only_demo import Model
from partfield.config import setup

@torch.no_grad()
@torch.autocast(device_type='cuda', dtype=torch.bfloat16)
def obtain_partfield_feats(
    partfield_model,
    points_enc,
    points_dec,
):  
    bbmin = points_enc.min(dim=-2, keepdim=True)[0] 
    bbmax = points_enc.max(dim=-2, keepdim=True)[0]
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * 0.9 / (bbmax - bbmin).amax(dim=-1, keepdim=True)
    points_enc = (points_enc - center) * scale
    points_dec = (points_dec - center) * scale

    pc_feat = partfield_model.pvcnn(points_enc, points_enc)
    planes = partfield_model.triplane_transformer(pc_feat)
    sdf_planes, part_planes = torch.split(planes, [64, planes.shape[2] - 64], dim=2)
    point_feat = sample_triplane_feat(part_planes, points_dec)
    return point_feat


def get_partfield_model(device='cuda', *, pretrained=True):
    root = os.path.join(os.path.dirname(__file__), 'PartField')
    config_file = os.path.join(root, 'configs', 'final', 'demo.yaml')
    config = setup(argparse.Namespace(config_file=config_file, opts=[]), freeze=False)
    if pretrained:
        model = Model.load_from_checkpoint(
            os.path.join(root, 'model', 'model_objaverse.ckpt'),
            map_location="cpu",
            cfg=config,
        )
    else:
        model = Model(config)
    return model.eval().to(device=device)
