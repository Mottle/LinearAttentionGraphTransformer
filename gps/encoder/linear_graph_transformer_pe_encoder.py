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
        self.dim_kdfs = (
            getattr(cfg.gt, "pe_dim_kdfs", 4) if cfg.posenc_KDFS.enable else 0
        )
        self.dim_kbfs = (
            getattr(cfg.gt, "pe_dim_kdfs", 4) if cfg.posenc_KBFS.enable else 0
        )
        self.dim_tricount = (
            getattr(cfg.gt, "pe_dim_kdfs", 4) if cfg.posenc_TriCount.enable else 0
        )
        self.dim_landmark = (
            getattr(cfg.gt, "pe_dim_landmark", 16) if cfg.posenc_Landmark.enable else 0
        )
        self.total_dim = (
            self.dim_x
            + self.dim_rwse
            + self.dim_lap
            + self.dim_deg
            + self.dim_kdfs
            + self.dim_kbfs
            + self.dim_tricount
            + self.dim_landmark
        )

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
        self.num_kdfs_feats = cfg.posenc_KDFS.k_anchors if cfg.posenc_KDFS.enable else 0
        self.fc_kdfs = (
            nn.Linear(self.num_kdfs_feats, self.dim_kdfs, bias=False)
            if self.num_kdfs_feats > 0
            else nn.Identity()
        )
        self.num_kbfs_feats = cfg.posenc_KBFS.k_anchors if cfg.posenc_KBFS.enable else 0
        self.fc_kbfs = (
            nn.Linear(self.num_kbfs_feats, self.dim_kbfs, bias=False)
            if self.num_kbfs_feats > 0
            else nn.Identity()
        )
        self.num_tricount_feats = 1 if cfg.posenc_TriCount.enable else 0
        self.fc_tricount = (
            nn.Linear(self.num_tricount_feats, self.dim_tricount, bias=False)
            if self.num_tricount_feats > 0
            else nn.Identity()
        )
        self.num_landmark_feats = (
            cfg.posenc_Landmark.p_landmarks if cfg.posenc_Landmark.enable else 0
        )
        self.fc_landmark = (
            nn.Linear(self.num_landmark_feats, self.dim_landmark, bias=False)
            if self.num_landmark_feats > 0
            else nn.Identity()
        )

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
        if self.dim_kdfs > 0:
            kdfs = getattr(batch, "pestat_KDFS", None)
            if kdfs is None or kdfs.size(1) != self.num_kdfs_feats:
                kdfs = torch.zeros(N, self.num_kdfs_feats, device=x_emb.device)
            embeds.append(self.fc_kdfs(kdfs))
        if self.dim_kbfs > 0:
            kbfs = getattr(batch, "pestat_KBFS", None)
            if kbfs is None or kbfs.size(1) != self.num_kbfs_feats:
                kbfs = torch.zeros(N, self.num_kbfs_feats, device=x_emb.device)
            embeds.append(self.fc_kbfs(kbfs))
        if self.dim_tricount > 0:
            tricount = getattr(batch, "pestat_TriCount", None)
            if tricount is None or tricount.size(1) != self.num_tricount_feats:
                tricount = torch.zeros(N, self.num_tricount_feats, device=x_emb.device)
            embeds.append(self.fc_tricount(tricount))
        if self.dim_landmark > 0:
            lm = getattr(batch, "pestat_Landmark", None)
            if lm is None or lm.size(1) != self.num_landmark_feats:
                lm = torch.zeros(N, self.num_landmark_feats, device=x_emb.device)
            embeds.append(self.fc_landmark(lm))
        embeds.append(deg_emb)
        batch.x = torch.cat(embeds, dim=-1)
        return batch
