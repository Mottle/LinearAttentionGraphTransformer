import torch.nn as nn

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_node_encoder


@register_node_encoder("KBFS")
class KBFSNodeEncoder(nn.Module):
    """k-BFS Positional Encoding node encoder.

    Reads precomputed `batch.pestat_KBFS` (N, k_anchors) and projects
    to `dim_pe` via a linear layer.
    """

    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        pecfg = cfg.posenc_KBFS
        dim_pe = pecfg.dim_pe
        k = pecfg.k_anchors
        model_type = pecfg.model.lower()
        self.pass_as_var = pecfg.pass_as_var
        self.expand_x = expand_x and dim_emb - dim_pe > 0

        if self.expand_x:
            dim_in = cfg.share.dim_in
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)

        if model_type == "linear":
            self.encoder = nn.Linear(k, dim_pe)
        elif model_type == "mlp":
            layers = [
                nn.Linear(k, dim_pe * 2),
                nn.ReLU(),
                nn.Linear(dim_pe * 2, dim_pe),
            ]
            self.encoder = nn.Sequential(*layers)
        else:
            raise ValueError(
                f"KBFSNodeEncoder: Does not support '{model_type}' encoder model."
            )

    def forward(self, batch):
        bfs_feats = getattr(batch, "pestat_KBFS", None)
        if bfs_feats is None:
            raise ValueError(
                "Precomputed 'pestat_KBFS' variable is required for KBFSNodeEncoder; "
                "set config 'posenc_KBFS.enable' to True"
            )
        pos_enc = self.encoder(bfs_feats)
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x
        batch.x = torch.cat((h, pos_enc), 1)
        if self.pass_as_var:
            batch.pe_KBFS = pos_enc
        return batch
