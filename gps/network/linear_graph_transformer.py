import torch
import torch.nn as nn

import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_network
from torch_geometric.utils import degree

from gps.encoder.linear_graph_transformer_pe_encoder import (
    LinearGraphTransformerPEEncoder,
)
from gps.head.san_graph import SANGraphHead
from gps.layer.linear_graph_transformer_layer import LinearGraphTransformerLayer
from gps.network.gps_model import FeatureEncoder


def _use_standard_encoder():
    enc_name = cfg.dataset.node_encoder_name
    return enc_name not in ["LinearNode", "LinearNode+RWSE", "LinearNode+LapPE"]


@register_network("LinearGraphTransformer")
class LinearGraphTransformer(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        dim_h = cfg.gt.dim_hidden
        num_layers = cfg.gt.layers
        dropout = float(getattr(cfg.gt, "dropout", 0.1))
        n_heads = cfg.gt.n_heads

        self.use_std_enc = _use_standard_encoder()
        self.dim_deg = getattr(cfg.gt, "pe_dim_deg", 4)

        # Extra PEs in standard encoder path
        self._extra_pe = []
        if cfg.posenc_KDFS.enable:
            self._extra_pe.append(
                ("KDFS", cfg.posenc_KDFS.k_anchors, getattr(cfg.gt, "pe_dim_kdfs", 4))
            )
        if cfg.posenc_KBFS.enable:
            self._extra_pe.append(
                ("KBFS", cfg.posenc_KBFS.k_anchors, getattr(cfg.gt, "pe_dim_kdfs", 4))
            )
        if cfg.posenc_TriCount.enable:
            self._extra_pe.append(("TriCount", 1, getattr(cfg.gt, "pe_dim_kdfs", 4)))
        if cfg.posenc_Landmark.enable:
            self._extra_pe.append(
                (
                    "Landmark",
                    cfg.posenc_Landmark.p_landmarks,
                    getattr(cfg.gt, "pe_dim_landmark", 16),
                )
            )

        if self.use_std_enc:
            self.encoder = FeatureEncoder(dim_in)
            self.total_pe_dim = self.encoder.dim_in
            if self._extra_pe:
                self.fc_deg_pe = nn.Linear(1, dim_h)
                for name, n_feats, n_dim in self._extra_pe:
                    setattr(self, f"fc_{name.lower()}", nn.Linear(n_feats, dim_h))
            else:
                self.proj = nn.Identity()
        else:
            self.encoder = LinearGraphTransformerPEEncoder(dim_in, dim_h)
            self.total_pe_dim = self.encoder.total_dim
            self.proj = (
                nn.Identity()
                if self.total_pe_dim == dim_h
                else nn.Linear(self.total_pe_dim, dim_h)
            )

        self.edge_encoder = None
        self.edge_dim = 0
        if not self.use_std_enc and cfg.dataset.edge_encoder:
            if "PNA" in cfg.gt.layer_type:
                self.edge_dim = min(128, cfg.gnn.dim_inner)
            else:
                self.edge_dim = cfg.gnn.dim_inner
            EdgeEncoder = register.edge_encoder_dict[cfg.dataset.edge_encoder_name]
            self.edge_encoder = EdgeEncoder(self.edge_dim)

        self.layers = nn.ModuleList(
            [
                LinearGraphTransformerLayer(dim_h, dropout=dropout, num_heads=n_heads)
                for _ in range(num_layers)
            ]
        )
        self.head = SANGraphHead(
            dim_in=dim_h,
            dim_out=dim_out,
            L=cfg.gnn.layers_post_mp,
        )

    def _perturb(self, x, pct):
        N = x.size(0)
        k = min(max(1, int(N * pct / 100.0)), N // 2)
        idx = torch.arange(N, device=x.device)
        perm = torch.randperm(N, device=x.device)
        swap_idx = perm[:k]
        swap_with = perm[k : 2 * k]
        idx[swap_idx], idx[swap_with] = idx[swap_with].clone(), idx[swap_idx].clone()
        return x[idx], idx

    def _invert_perm(self, idx):
        inv = torch.empty_like(idx)
        inv[idx] = torch.arange(idx.size(0), device=idx.device, dtype=torch.long)
        return inv

    def forward(self, batch):
        batch = self.encoder(batch)

        if self.use_std_enc and self._extra_pe:
            N = batch.x.size(0)
            h = batch.x
            for name, n_feats, n_dim in self._extra_pe:
                raw = getattr(batch, f"pestat_{name}", None)
                if raw is None or raw.size(0) != N:
                    raw = torch.zeros(N, n_feats, device=batch.x.device)
                h = h + getattr(self, f"fc_{name.lower()}")(raw)
            deg = degree(batch.edge_index[0], num_nodes=N).float().view(-1, 1)
            h = h + self.fc_deg_pe(deg)
            batch.x = h
        else:
            batch.x = self.proj(batch.x)

        edge_index = batch.edge_index
        edge_attr = batch.edge_attr if hasattr(batch, "edge_attr") else None
        if self.edge_encoder is not None:
            batch = self.edge_encoder(batch)
            edge_attr = batch.edge_attr

        P = max(getattr(cfg.gt, "perm_ensemble", 1), 1)
        pct = getattr(cfg.gt, "perm_pct", 20)

        if self.training and P > 1:
            orig_x = batch.x
            all_logits = []
            for _ in range(P):
                h, perm = self._perturb(orig_x, pct)
                inv = self._invert_perm(perm)
                ei = inv[edge_index]
                for layer in self.layers:
                    h = layer(h, ei, edge_attr)
                batch.x = h
                pred, _ = self.head(batch)
                all_logits.append(pred)
            logits = torch.stack(all_logits, dim=0)
            pred = logits.mean(dim=0)
            self._consistency_loss = logits.var(dim=0).mean() * cfg.gt.perm_lambda
            return pred, batch.y
        else:
            self._consistency_loss = torch.tensor(0.0, device=batch.x.device)
            h = batch.x
            for layer in self.layers:
                h = layer(h, edge_index, edge_attr)
            batch.x = h
            return self.head(batch)
