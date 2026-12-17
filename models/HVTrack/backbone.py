"""CXTrack3D DGCNN with device-independent sampling and batched index tracking."""

import torch
from torch import nn

from modules.layers import point_mlp

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
except ImportError:
    furthest_point_sample = None

try:
    from pytorch3d.ops import knn_points, sample_farthest_points
except ImportError:
    knn_points = sample_farthest_points = None


@torch.no_grad()
def farthest_indices(xyz, count):
    if furthest_point_sample is not None and xyz.is_cuda and xyz.dtype == torch.float32:
        return furthest_point_sample(xyz.contiguous(), count).long()
    # PointNet++ starts at index zero, then skips candidates near the origin.
    valid = xyz.square().sum(-1) > 1e-3
    if sample_farthest_points is not None and xyz.is_cuda:
        # Duplicating the initial center gives excluded candidates zero distance.
        points = torch.where(valid.unsqueeze(-1), xyz, xyz[:, :1])
        indices = sample_farthest_points(points, K=count)[1]
        rest = indices[:, 1:]
        fallback = valid.long().argmax(dim=1, keepdim=True)
        indices[:, 1:] = torch.where(valid.gather(1, rest), rest, fallback)
        return indices
    batch, n, _ = xyz.shape
    indices = torch.zeros(batch, count, dtype=torch.long, device=xyz.device)
    distances = xyz.new_full((batch, n), torch.inf).masked_fill_(~valid, -1)
    rows = torch.arange(batch, device=xyz.device)
    for i in range(1, count):
        center = xyz[rows, indices[:, i - 1]]
        distances = torch.minimum(distances, (xyz - center[:, None]).square().sum(-1))
        indices[:, i] = distances.argmax(-1)
    return indices


class EdgeConv(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = list(cfg.mlps)
        channels[0] = 2 * channels[0] + (6 if cfg.use_xyz else 0)
        self.shared_mlp = point_mlp(*channels, spatial=True)
        self.cfg = cfg

    def forward(self, xyz, feat, npoints):
        batch = xyz.size(0)
        if self.cfg.sample_method == "FPS":
            idx = farthest_indices(xyz, npoints)
        elif self.cfg.sample_method == "Range":
            idx = torch.arange(npoints, device=xyz.device).expand(batch, -1)
        else:
            raise ValueError(f"Unknown point sampler {self.cfg.sample_method}")
        rows = torch.arange(batch, device=xyz.device)[:, None]
        centers = xyz[rows, idx]
        k = min(self.cfg.nsample, xyz.size(1))
        with torch.no_grad():
            if knn_points is not None and xyz.is_cuda:
                neighbors = knn_points(centers, xyz, K=k).idx
            else:
                neighbors = torch.cdist(centers, xyz).topk(k, largest=False).indices

        points = feat.transpose(1, 2) if feat is not None else None
        if self.cfg.use_xyz:
            points = xyz if points is None else torch.cat((points, xyz), -1)
        local = points[rows[:, :, None], neighbors]
        anchor = points[rows, idx].unsqueeze(2).expand_as(local)
        edges = torch.cat((local - anchor, anchor), -1).permute(0, 3, 1, 2).contiguous()
        return centers, self.shared_mlp(edges).max(-1).values, idx


class DGCNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.SA_modules = nn.ModuleList(EdgeConv(layer) for layer in cfg.layers_cfg)
        self.fc = point_mlp(cfg.layers_cfg[-1].mlps[-1], cfg.out_channels)
        self.downsample_ratios = cfg.downsample_ratios

    def forward(self, pcd):
        xyz = pcd[..., :3].contiguous()
        feat = pcd[..., 3:].transpose(1, 2) if pcd.size(-1) > 3 else None
        idx = torch.arange(pcd.size(1), device=pcd.device).expand(pcd.size(0), -1)
        for layer, ratio in zip(self.SA_modules, self.downsample_ratios, strict=True):
            xyz, feat, selected = layer(xyz, feat, pcd.size(1) // ratio)
            idx = idx.gather(1, selected)
        return {"xyz": xyz, "feat": self.fc(feat), "idx": idx, "geo_feat": feat}
