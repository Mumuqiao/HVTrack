"""CXTrack3D EXRPN with a per-proposal observation angle head."""

import torch
from torch import nn

from modules.layers import point_mlp


class LocalTransformerLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.feat_dim
        self.attn = nn.MultiheadAttention(dim, cfg.num_heads, cfg.attn_dropout)
        self.pre_norm = nn.LayerNorm(dim)
        self.radius = cfg.radius
        self.pos_emb = point_mlp(3, dim, dim)
        self.mask_emb = point_mlp(1, dim)
        self.sigma_n2 = cfg.sigma_n2
        self.center_emb = point_mlp(1, dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, feat, xyz, center_xyz, mask_ref):
        with torch.no_grad():
            mask = torch.cdist(center_xyz, center_xyz) >= self.radius
            mask.diagonal(dim1=1, dim2=2).fill_(False)
            mask = mask.repeat_interleave(self.attn.num_heads, dim=0)
        score = torch.exp(-0.5 * self.sigma_n2 * center_xyz.square().sum(-1))
        x = feat.permute(2, 0, 1)
        norm = self.pre_norm(x)
        q = norm + self.pos_emb(xyz.transpose(1, 2).contiguous()).permute(2, 0, 1)
        me = self.mask_emb(mask_ref[:, None]).permute(2, 0, 1)
        ce = self.center_emb(score[:, None]).permute(2, 0, 1)

        def attend(value):
            return self.attn(q, q, value, attn_mask=mask)[0]

        # Run all three attention dropouts before the residual dropout.
        content, foreground, proximity = attend(norm), attend(me), attend(ce)
        x = x + self.dropout(content) + foreground + proximity
        return x.permute(1, 2, 0)


class VoteTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(LocalTransformerLayer(layer) for layer in cfg.layers_cfg)

    def forward(self, feat, xyz, center, mask):
        for layer in self.layers:
            feat = layer(feat, xyz, center, mask)
        return feat


class EXRPN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.feat_dim
        self.transformer = VoteTransformer(cfg.transformer_cfg)
        self.fc_mask = point_mlp(dim, dim, dim, 1)
        self.fc_center = point_mlp(dim + 3, dim, dim, dim + 3)
        self.fc_refine = point_mlp(dim + 3, dim, dim, dim, dim, 5)
        self.alpha_fc_proposal = point_mlp(dim + 3, dim, dim, 2)

    def forward(self, search_xyz, search_feat):
        mask = self.fc_mask(search_feat).squeeze(1)
        xyz = search_xyz.transpose(1, 2)
        offsets = self.fc_center(torch.cat((search_feat, xyz), 1))
        center = search_xyz + offsets[:, -3:].transpose(1, 2).contiguous()
        votes = self.transformer(search_feat + offsets[:, :-3], search_xyz, center, mask)
        features = torch.cat((xyz, votes), 1)
        boxes = self.fc_refine(features).transpose(1, 2).contiguous()
        return {
            "search_mask_pred": mask,
            "center_xyz": center,
            "refined_bboxes": torch.cat((boxes[..., :3] + center, boxes[..., 3:]), -1),
            "estimation_alpha": self.alpha_fc_proposal(features).transpose(1, 2).contiguous(),
        }
