"""HVTrack transformer and per-frame entries for relative-pose-aware memory."""

from typing import NamedTuple

import torch
from torch import nn

from modules.transformer_layer import TransformerLayer


class Template(NamedTuple):
    xyz: torch.Tensor
    features: tuple
    mask: torch.Tensor
    alpha: torch.Tensor


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(
            TransformerLayer(layer, cpa_scoring=cfg.cpa_scoring) for layer in cfg.layers_cfg
        )

    def forward(self, frame, templates, mask=None, alpha=None):
        xyz, feat = frame["xyz"], frame["feat"]
        if templates:
            refs = torch.stack([t.xyz for t in templates], 1)
            masks = torch.stack([t.mask for t in templates], 1)
            poses = torch.stack([t.alpha for t in templates], 1)
        else:
            # First frame uses its own layer input, annotated mask and angle.
            refs, masks, poses = xyz[:, None], mask[:, None], alpha[:, None]
        features = []
        for i, layer in enumerate(self.layers):
            keys = (
                torch.stack([t.features[i] for t in templates], 2)
                if templates
                else feat.unsqueeze(2)
            )
            out = layer(
                {
                    "feat": feat,
                    "xyz": xyz,
                    "mem_feat": keys,
                    "mem_xyz": refs,
                    "mem_mask": masks[:, None],
                    "mem_alpha": poses,
                }
            )
            feat = out["feat"]
            features.append(out["mem_feat"])
        return feat, tuple(features)
