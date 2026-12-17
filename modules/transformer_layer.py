"""HVTrack relative pose, base-expansion cross attention and context pooling."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from models.HVTrack.backbone import EdgeConv

from .layers import point_mlp


@torch.no_grad()
def attention_votes(attention):
    """Distribute each template point's vote across search points, then average per scale."""
    # [batch, search, template]. Accumulate in FP32 for half-precision attention maps.
    if attention.dtype in (torch.float16, torch.bfloat16):
        attention = attention.float()
    support = attention.sum(dim=1, keepdim=True)
    return (attention / (support + 1e-8)).mean(dim=2)


class CrossMultiheadAttention(nn.Module):
    """Split the attention heads equally over global and local template tokens."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, *, pre_dropout_map=True):
        super().__init__()
        if num_heads % 2 or embed_dim % num_heads:
            raise ValueError("Cross attention requires an even head count dividing embed_dim")
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.pre_dropout_map = pre_dropout_map
        self.q1 = nn.Linear(embed_dim, embed_dim // 2, bias=False)
        self.kv1 = nn.Linear(embed_dim, embed_dim, bias=False)
        self.q2 = nn.Linear(embed_dim, embed_dim // 2, bias=False)
        self.kv2 = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj1 = nn.Linear(embed_dim // 2, embed_dim // 2)
        self.proj2 = nn.Linear(embed_dim // 2, embed_dim // 2)
        for layer in (self.q1, self.kv1, self.q2, self.kv2):
            nn.init.xavier_uniform_(layer.weight)
        for layer in (self.proj1, self.proj2):
            nn.init.zeros_(layer.bias)

    def _attend(self, q, kv, projection):
        n, batch, channels = q.shape

        def heads(x):
            return x.reshape(x.size(0), -1, self.head_dim).transpose(0, 1)

        k, v = kv.chunk(2, dim=-1)
        scores = torch.bmm(heads(q), heads(k).transpose(1, 2)) * self.scale
        probabilities = scores.softmax(-1)
        weights = self.attn_drop(probabilities)
        features = torch.bmm(weights, heads(v)).transpose(0, 1).reshape(n, batch, channels)
        # BEA always uses dropout. Voting ranks points from the undropped probabilities.
        attention = probabilities if self.pre_dropout_map else weights
        return projection(features), attention.reshape(batch, -1, n, kv.size(0)).mean(1)

    def forward(self, query, global_kv, local_kv):
        return (
            self._attend(self.q1(query), self.kv1(global_kv), self.proj1),
            self._attend(self.q2(query), self.kv2(local_kv), self.proj2),
        )


class SelfMultiheadAttention(nn.Module):
    """Separate projections preserve the trained HVTrack parameter layout."""

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight"):
            weight = nn.Parameter(torch.empty(embed_dim, embed_dim))
            nn.init.xavier_uniform_(weight)
            self.register_parameter(name, weight)

    def forward(self, query, key, value):
        return F.multi_head_attention_forward(
            query,
            key,
            value,
            self.embed_dim,
            self.num_heads,
            None,
            None,
            None,
            None,
            False,
            self.dropout,
            self.out_proj.weight,
            self.out_proj.bias,
            training=self.training,
            use_separate_proj_weight=True,
            q_proj_weight=self.q_proj_weight,
            k_proj_weight=self.k_proj_weight,
            v_proj_weight=self.v_proj_weight,
        )


class TransformerLayer(nn.Module):
    def __init__(self, cfg, *, cpa_scoring="voting"):
        super().__init__()
        if cpa_scoring not in ("voting", "legacy_mean"):
            raise ValueError(f"Unknown CPA scoring rule: {cpa_scoring}")
        self.cpa_scoring = cpa_scoring
        dim = cfg.feat_dim
        args = dim, cfg.num_heads, cfg.attn_dropout
        self.mem_s_attn = SelfMultiheadAttention(*args)
        self.s_attn = SelfMultiheadAttention(*args)
        self.c_attn = CrossMultiheadAttention(*args, pre_dropout_map=cpa_scoring == "voting")
        self.mem_ffn = point_mlp(dim + 3, dim, dim, pre_norm=True)
        self.proj_to_mem = point_mlp(dim, dim, dim, pre_norm=True)
        self.pre_norm1 = nn.LayerNorm(dim)
        self.pre_norm2 = nn.LayerNorm(dim)
        self.pre_mem_norm = nn.LayerNorm(dim)
        self.global_norm2 = nn.LayerNorm(dim)
        self.c_mem_norm = nn.LayerNorm(dim)

        def feed_forward():
            return nn.Sequential(
                nn.Linear(dim, cfg.ffn_cfg.hidden_dim),
                nn.ReLU(),
                nn.Dropout(cfg.ffn_cfg.dropout),
                nn.Linear(cfg.ffn_cfg.hidden_dim, dim),
            )

        self.shape_ffn = feed_forward()
        self.shape_ffn_norm = nn.LayerNorm(dim)
        self.shape_ffn_dropout = nn.Dropout(cfg.ffn_cfg.dropout)
        self.SA_module = EdgeConv(
            SimpleNamespace(sample_method="FPS", mlps=[dim] * 4, use_xyz=True, nsample=32)
        )
        self.pool = bool(cfg.get("sp_cfg"))
        if self.pool:
            self.f1 = nn.Linear(cfg.sp_cfg.f1, 1)
            self.f2 = nn.Linear(cfg.sp_cfg.f2, 1)
            self.f3 = nn.Linear(cfg.sp_cfg.f3, 1)
        self.seq_norm = nn.LayerNorm(dim)
        self.ffn = feed_forward()
        self.pre_ffn_norm = nn.LayerNorm(dim)
        self.ffn_dropout = nn.Dropout(cfg.ffn_cfg.dropout)
        self.q_pos_emb = point_mlp(3, dim, dim)
        self.m_pos_emb = point_mlp(3, dim, dim)
        self.pos_emb = point_mlp(3, dim, dim)
        self.after_pos_norm1 = nn.LayerNorm(dim)
        self.after_pos_norm2 = nn.LayerNorm(dim)
        self.after_pos_norm3 = nn.LayerNorm(dim)
        self.mem_s_dropout = nn.Dropout(cfg.dropout)
        self.c_dropout = nn.Dropout(cfg.dropout)
        self.s_dropout = nn.Dropout(cfg.dropout)

    def _template_features(self, feat, xyz, mask, alpha):
        # RPM (Eq. 1). Repeat each angle pair across just its own frame.
        _, _, frames, points = feat.shape
        pose = alpha.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, points)
        tokens = torch.cat((feat, mask, pose), 1).flatten(2)
        tokens = self.mem_ffn(tokens).permute(2, 0, 1)
        xyz = xyz.flatten(1, 2).contiguous()
        pos = self.m_pos_emb(xyz.transpose(1, 2).contiguous()).permute(2, 0, 1)
        norm = self.pre_mem_norm(tokens)
        q = self.after_pos_norm1(norm + pos)
        tokens = tokens + self.mem_s_dropout(self.mem_s_attn(q, q, norm)[0])
        tokens = tokens + self.shape_ffn_dropout(self.shape_ffn(self.shape_ffn_norm(tokens)))
        # BEA expansion branch uses EdgeConv on one eighth of the historical points.
        _, global_feat, _ = self.SA_module(
            xyz, tokens.permute(1, 2, 0).contiguous(), max(1, frames * points // 8)
        )
        return self.global_norm2(global_feat.permute(2, 0, 1)), self.c_mem_norm(tokens)

    def _pool_context(self, x, scores):
        # Compress the low, middle and high response groups independently.
        order = scores.argsort(dim=1)
        ranked = x.permute(1, 2, 0).gather(2, order[:, None].expand(-1, x.size(2), -1))
        n = x.size(0)
        parts = ranked.split((n // 4, n // 2, n - n // 4 - n // 2), dim=2)
        tokens = []
        for part, projection in zip(parts, (self.f1, self.f2, self.f3)):
            if not part.size(-1) or part.size(-1) % projection.in_features:
                raise ValueError("Search point count is incompatible with context pooling widths")
            groups = part.unflatten(-1, (-1, projection.in_features))
            tokens.append(projection(groups).squeeze(-1))
        return torch.cat(tokens, -1).permute(2, 0, 1)

    def forward(self, inputs):
        feat, xyz = inputs["feat"], inputs["xyz"]
        # Save the layer input, before the current frame attends to its history.
        projected = self.proj_to_mem(feat)
        global_kv, local_kv = self._template_features(
            inputs["mem_feat"], inputs["mem_xyz"], inputs["mem_mask"], inputs["mem_alpha"]
        )
        x = feat.permute(2, 0, 1)
        pos = self.q_pos_emb(xyz.transpose(1, 2).contiguous()).permute(2, 0, 1)
        q = self.after_pos_norm2(self.pre_norm1(x) + pos)
        (gx, ga), (lx, la) = self.c_attn(q, global_kv, local_kv)
        x = x + self.c_dropout(torch.cat((gx, lx), -1))
        norm = self.pre_norm2(x)
        context = norm
        if self.pool:
            if self.cpa_scoring == "voting":
                scores = attention_votes(ga) + attention_votes(la)
            else:
                # Original Eq. (11) implementation for existing checkpoints.
                scores = ga.detach().mean(-1) + la.detach().mean(-1)
            context = self._pool_context(norm, scores)
        context = self.seq_norm(context)
        pos = self.pos_emb(xyz.transpose(1, 2).contiguous()).permute(2, 0, 1)
        q = self.after_pos_norm3(norm + pos)
        x = x + self.s_dropout(self.s_attn(q, context, context)[0])
        x = x + self.ffn_dropout(self.ffn(self.pre_ffn_norm(x)))
        return {"feat": x.permute(1, 2, 0), "xyz": xyz, "mem_feat": projected}
