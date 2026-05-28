import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_network
from torch_geometric.nn import GATConv

from gps.network.gps_model import FeatureEncoder


def _get_act(name):
    if name == "none" or name is None:
        return nn.Identity()
    return register.act_dict[name]()


class GlobalAttn(nn.Module):
    def __init__(
        self, hidden_channels, heads, num_layers, beta, dropout, qk_shared=True
    ):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.heads = heads
        self.num_layers = num_layers
        self.beta = beta
        self.dropout = dropout
        self.qk_shared = qk_shared
        self.act = _get_act(getattr(cfg.gt, "activation", "relu"))

        if self.beta < 0:
            self.betas = nn.Parameter(torch.zeros(num_layers, heads * hidden_channels))
        else:
            self.betas = nn.Parameter(
                torch.ones(num_layers, heads * hidden_channels) * self.beta
            )

        self.h_lins = nn.ModuleList()
        if not self.qk_shared:
            self.q_lins = nn.ModuleList()
        self.k_lins = nn.ModuleList()
        self.v_lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        for _ in range(num_layers):
            self.h_lins.append(
                nn.Linear(heads * hidden_channels, heads * hidden_channels)
            )
            if not self.qk_shared:
                self.q_lins.append(
                    nn.Linear(heads * hidden_channels, heads * hidden_channels)
                )
            self.k_lins.append(
                nn.Linear(heads * hidden_channels, heads * hidden_channels)
            )
            self.v_lins.append(
                nn.Linear(heads * hidden_channels, heads * hidden_channels)
            )
            self.lns.append(nn.LayerNorm(heads * hidden_channels))
        self.lin_out = nn.Linear(heads * hidden_channels, heads * hidden_channels)

    def reset_parameters(self):
        for h_lin in self.h_lins:
            h_lin.reset_parameters()
        if not self.qk_shared:
            for q_lin in self.q_lins:
                q_lin.reset_parameters()
        for k_lin in self.k_lins:
            k_lin.reset_parameters()
        for v_lin in self.v_lins:
            v_lin.reset_parameters()
        for ln in self.lns:
            ln.reset_parameters()
        if self.beta < 0:
            nn.init.xavier_normal_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta)
        self.lin_out.reset_parameters()

    def forward(self, x, batch=None):
        seq_len, _ = x.size()

        if batch is None:
            batch = torch.zeros(seq_len, dtype=torch.long, device=x.device)

        n_graphs = int(batch.max().item()) + 1

        for i in range(self.num_layers):
            h = self.h_lins[i](x)
            k = F.sigmoid(self.k_lins[i](x)).view(
                seq_len, self.hidden_channels, self.heads
            )
            if self.qk_shared:
                q = k
            else:
                q = F.sigmoid(self.q_lins[i](x)).view(
                    seq_len, self.hidden_channels, self.heads
                )
            v = self.v_lins[i](x).view(seq_len, self.hidden_channels, self.heads)

            D = self.hidden_channels
            H = self.heads
            num = torch.zeros(seq_len, D, H, device=x.device)
            den = torch.zeros(seq_len, 1, H, device=x.device)

            for h_idx in range(H):
                k_h = k[:, :, h_idx]
                v_h = v[:, :, h_idx]
                q_h = q[:, :, h_idx]

                prod = k_h.unsqueeze(-1) * v_h.unsqueeze(1)
                kv_g = torch.zeros(n_graphs, D, D, device=x.device)
                kv_g.index_add_(0, batch, prod)

                k_sum_g = torch.zeros(n_graphs, D, device=x.device)
                k_sum_g.index_add_(0, batch, k_h)

                num_h = torch.bmm(q_h.unsqueeze(1), kv_g[batch]).squeeze(1)
                den_h = (q_h * k_sum_g[batch]).sum(dim=-1, keepdim=True)

                num[:, :, h_idx] = num_h
                den[:, :, h_idx] = den_h

            if self.beta < 0:
                beta = F.sigmoid(self.betas[i]).unsqueeze(0)
            else:
                beta = self.betas[i].unsqueeze(0)
            x = (num / den).reshape(seq_len, -1)
            x = self.lns[i](x) * (h + beta)
            x = self.act(self.lin_out(x))
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x


@register_network("Polynormer")
class Polynormer(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()

        dim_h = cfg.gt.dim_hidden
        local_layers = cfg.gt.local_layers
        global_layers = cfg.gt.global_layers
        heads = cfg.gt.n_heads
        dropout = float(getattr(cfg.gt, "dropout", 0.5))
        raw_gd = float(getattr(cfg.gt, "global_dropout", -1.0))
        global_dropout = dropout if raw_gd < 0 else raw_gd
        in_dropout = float(getattr(cfg.gt, "in_dropout", 0.15))
        beta = float(getattr(cfg.gt, "beta", -1.0))
        pre_ln = getattr(cfg.gt, "pre_ln", False)
        qk_shared = getattr(cfg.gt, "qk_shared", True)

        self._global = True
        self.in_drop = in_dropout
        self.dropout_val = dropout
        self.pre_ln = pre_ln
        self.act = _get_act(getattr(cfg.gt, "activation", "relu"))

        self.beta = beta
        if beta < 0:
            self.betas = nn.Parameter(torch.zeros(local_layers, heads * dim_h))
        else:
            self.betas = nn.Parameter(torch.ones(local_layers, heads * dim_h) * beta)

        self.encoder = FeatureEncoder(dim_in)
        enc_dim = self.encoder.dim_in

        self.lin_in = nn.Linear(enc_dim, heads * dim_h)

        self.h_lins = nn.ModuleList()
        self.local_convs = nn.ModuleList()
        self.lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        if self.pre_ln:
            self.pre_lns = nn.ModuleList()

        for _ in range(local_layers):
            self.h_lins.append(nn.Linear(heads * dim_h, heads * dim_h))
            self.local_convs.append(
                GATConv(
                    dim_h * heads,
                    dim_h,
                    heads=heads,
                    concat=True,
                    add_self_loops=False,
                    bias=False,
                )
            )
            self.lins.append(nn.Linear(heads * dim_h, heads * dim_h))
            self.lns.append(nn.LayerNorm(heads * dim_h))
            if self.pre_ln:
                self.pre_lns.append(nn.LayerNorm(heads * dim_h))

        self.ln = nn.LayerNorm(heads * dim_h)
        self.global_attn = GlobalAttn(
            dim_h, heads, global_layers, beta, global_dropout, qk_shared
        )

        GNNHead = register.head_dict[cfg.gnn.head]
        self.head = GNNHead(heads * dim_h, dim_out)

    def reset_parameters(self):
        for local_conv in self.local_convs:
            local_conv.reset_parameters()
        for lin in self.lins:
            lin.reset_parameters()
        for h_lin in self.h_lins:
            h_lin.reset_parameters()
        for ln in self.lns:
            ln.reset_parameters()
        if self.pre_ln:
            for p_ln in self.pre_lns:
                p_ln.reset_parameters()
        self.lin_in.reset_parameters()
        self.ln.reset_parameters()
        self.global_attn.reset_parameters()
        if hasattr(self.head, "reset_parameters"):
            self.head.reset_parameters()
        if self.beta < 0:
            nn.init.xavier_normal_(self.betas)
        else:
            nn.init.constant_(self.betas, self.beta)

    def forward(self, batch):
        self.head._global = self._global
        batch = self.encoder(batch)
        x = batch.x

        x = F.dropout(x, p=self.in_drop, training=self.training)
        x = self.lin_in(x)
        x = F.dropout(x, p=self.dropout_val, training=self.training)

        x_local = 0
        for i, local_conv in enumerate(self.local_convs):
            if self.pre_ln:
                x = self.pre_lns[i](x)
            h = self.act(self.h_lins[i](x))
            x = local_conv(x, batch.edge_index) + self.lins[i](x)
            x = self.act(x)
            x = F.dropout(x, p=self.dropout_val, training=self.training)
            if self.beta < 0:
                beta_val = F.sigmoid(self.betas[i]).unsqueeze(0)
            else:
                beta_val = self.betas[i].unsqueeze(0)
            x = (1 - beta_val) * self.lns[i](h * x) + beta_val * x
            x_local = x_local + x

        if self._global:
            g_batch = (
                batch.batch
                if hasattr(batch, "batch") and batch.batch is not None
                else None
            )
            x_global = self.global_attn(self.ln(x_local), g_batch)
            batch.x = x_global
        else:
            batch.x = x_local

        return self.head(batch)
