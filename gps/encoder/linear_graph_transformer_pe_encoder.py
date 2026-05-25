import torch
import torch.nn as nn

from torch_geometric.graphgym.config import cfg
from torch_geometric.utils import degree


class LinearGraphTransformerPEEncoder(nn.Module):
    """Positional encoding encoder for LinearGraphTransformer model.

    Projects raw node features and multiple PEs (RWSE, LapPE, degree)
    into a unified embedding space via separate linear projections.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.dim_x = getattr(cfg.gt, "pe_dim_x", 16)
        self.dim_rwse = (
            getattr(cfg.gt, "pe_dim_rwse", 6) if cfg.posenc_RWSE.enable else 0
        )
        self.dim_lap = (
            getattr(cfg.gt, "pe_dim_lap", 6) if cfg.posenc_LapPE.enable else 0
        )
        self.dim_deg = getattr(cfg.gt, "pe_dim_deg", 4)
        self.total_dim = self.dim_x + self.dim_rwse + self.dim_lap + self.dim_deg

        self.fc_x = nn.Linear(dim_in, self.dim_x, bias=False)
        self.num_rwse_steps = (
            len(cfg.posenc_RWSE.kernel.times) if cfg.posenc_RWSE.enable else 0
        )
        self.fc_rwse = (
            nn.Linear(self.num_rwse_steps, self.dim_rwse, bias=False)
            if self.num_rwse_steps > 0
            else nn.Identity()
        )
        self.fc_lap = (
            nn.Linear(12, self.dim_lap, bias=False)
            if self.dim_lap > 0
            else nn.Identity()
        )
        self.fc_deg = nn.Linear(1, self.dim_deg, bias=False)

    def forward(self, batch):
        N = batch.x.size(0)

        x_emb = self.fc_x(batch.x)
        deg = degree(batch.edge_index[0], num_nodes=N).float().view(-1, 1)
        deg_emb = self.fc_deg(deg)

        embeds = [x_emb]
        if self.dim_rwse > 0:
            rwse = getattr(batch, "pestat_RWSE", None)
            if rwse is None or rwse.size(1) != self.num_rwse_steps:
                rwse = torch.zeros(N, self.num_rwse_steps, device=x_emb.device)
            embeds.append(self.fc_rwse(rwse))
        if self.dim_lap > 0:
            eigvecs = getattr(batch, "EigVecs", None)
            if eigvecs is None or eigvecs.size(1) != 12:
                eigvecs = torch.zeros(N, 12, device=x_emb.device)
            elif torch.isnan(eigvecs).any() or torch.isinf(eigvecs).any():
                eigvecs = torch.zeros(N, 12, device=x_emb.device)
            embeds.append(self.fc_lap(eigvecs))
        embeds.append(deg_emb)
        batch.x = torch.cat(embeds, dim=-1)
        return batch
