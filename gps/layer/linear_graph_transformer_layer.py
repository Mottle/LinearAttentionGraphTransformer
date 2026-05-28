import torch
import torch.nn as nn

from fla.layers import GatedDeltaNet as FLA_GatedDeltaNet
from torch_geometric.graphgym.config import cfg
from torch_scatter import scatter_add


class FeatureFusion(nn.Module):
    """Feature fusion module for combining global and structural channels.

    Modes:
        "sum":   h_in + h_struct + h_global
        "gate":  g = sigma(Linear(concat[h_struct, h_global])),
                 h = h_in + g * h_struct + (1-g) * h_global
        "dense": h = h_in + MLP(concat[h_struct, h_global])
    """

    def __init__(self, dim_h):
        super().__init__()
        self.mode = getattr(cfg.gt, "gdn_fusion", "gate")
        if self.mode == "gate":
            self.fusion_linear = nn.Linear(dim_h * 2, dim_h, bias=True)
        elif self.mode == "dense":
            self.fusion_mlp = nn.Sequential(
                nn.Linear(dim_h * 2, dim_h, bias=True),
                nn.ReLU(),
                nn.Linear(dim_h, dim_h, bias=True),
            )
        elif self.mode != "sum":
            raise ValueError(f"Unknown gdn_fusion mode: {self.mode}")

    def forward(self, h_in, h_struct, h_global):
        if self.mode == "sum":
            return h_in + h_struct + h_global
        if self.mode == "gate":
            gate = torch.sigmoid(
                self.fusion_linear(torch.cat([h_struct, h_global], dim=-1))
            )
            return h_in + gate * h_struct + (1 - gate) * h_global
        return h_in + self.fusion_mlp(torch.cat([h_struct, h_global], dim=-1))


class LinearGraphTransformerLayer(nn.Module):
    """Linear Graph Transformer layer with dual linear attention channels.

    Global channel applies a linear attention (e.g. Gated DeltaNet) directly
    on node features. Structural channel aggregates neighbor information via
    scatter_add before applying a second linear attention.
    """

    def __init__(self, dim_h, dropout=0.0, num_heads=4):
        super().__init__()
        use_sc = getattr(cfg.gt, "gdn_short_conv", False)
        head_dim = getattr(cfg.gt, "gdn_head_dim", 16)
        expand_v = getattr(cfg.gt, "gdn_expand_v", 2)
        fla_kw = dict(
            hidden_size=dim_h,
            num_heads=num_heads,
            head_dim=head_dim,
            expand_v=expand_v,
            use_short_conv=use_sc,
        )
        self.gdn_global = FLA_GatedDeltaNet(**fla_kw)
        self.dual_fla = getattr(cfg.gt, "dual_fla", True)
        self.gdn_struct = FLA_GatedDeltaNet(**fla_kw) if self.dual_fla else None
        if self.dual_fla:
            self.edge_to_node_proj = nn.Linear(dim_h, dim_h, bias=False)
            self.neighbor_proj = nn.Linear(dim_h, dim_h, bias=False)

        self.fusion = FeatureFusion(dim_h)
        self.norm1 = nn.LayerNorm(dim_h)
        self.norm2 = nn.LayerNorm(dim_h)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim_h, dim_h * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_h * 4, dim_h),
        )

    def forward(self, h, edge_index, edge_attr=None):
        N, D = h.shape
        h_in = h
        src, dst = edge_index

        h = self.norm1(h)

        h_struct = torch.zeros_like(h)
        if self.dual_fla:
            h_for_struct = h
            if edge_attr is not None:
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.view(-1, 1).float()
                node_edge_feat = scatter_add(
                    edge_attr.expand(-1, D) if edge_attr.size(1) == 1 else edge_attr,
                    dst,
                    dim=0,
                    dim_size=N,
                )
                h_for_struct = h + self.edge_to_node_proj(node_edge_feat)
            neighbor_msg = self.neighbor_proj(h_for_struct[src])
            h_neighbor = scatter_add(neighbor_msg, dst, dim=0, dim_size=N)
            deg = scatter_add(
                torch.ones(edge_index.size(1), device=h.device), dst, dim_size=N
            ).view(-1, 1)
            h_neighbor = h_neighbor / (deg + 1e-8)
            h_struct, *_ = self.gdn_struct(h_neighbor.unsqueeze(0).contiguous())
            h_struct = h_struct.squeeze(0)

        h_global, *_ = self.gdn_global(h.unsqueeze(0).contiguous())
        h_global = h_global.squeeze(0)

        h = self.fusion(h_in, h_struct, h_global)
        h = h + self.ffn(self.norm2(h))
        return h
