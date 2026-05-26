import torch
import torch.nn as nn

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_node_encoder


@register_node_encoder("KDFS")
class KDFSNodeEncoder(nn.Module):
    """k-DFS Positional Encoding node encoder.

    Reads precomputed `batch.pestat_KDFS` (N, 2*k_anchors) from the transform
    and projects to `dim_pe`. The main node encoder (e.g., TypeDictNode) is shrunk
    to (dim_emb - dim_pe) before concatenation with DFS encoding.
    """

    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        pecfg = cfg.posenc_KDFS
        k = pecfg.k_anchors
        dim_pe = pecfg.dim_pe
        num_dfs_feats = k * 2
        model_type = pecfg.model
        raw_norm_type = pecfg.raw_norm_type

        if model_type == "linear":
            self.encoder = nn.Linear(num_dfs_feats, dim_pe)
        elif model_type == "DeepSet":
            self.encoder = nn.Sequential(
                nn.Linear(num_dfs_feats, dim_pe * 2),
                nn.ReLU(),
                nn.Linear(dim_pe * 2, dim_pe),
            )
        else:
            raise ValueError(
                f"KDFSNodeEncoder: Does not support '{model_type}' encoder model."
            )

    def forward(self, batch):
        dfs = getattr(batch, "pestat_KDFS", None)
        if dfs is None:
            raise ValueError(
                "Precomputed 'pestat_KDFS' variable is required for KDFSNodeEncoder; "
                "set config 'posenc_KDFS.enable' to True"
            )
        pos_enc = self.encoder(dfs)
        if hasattr(batch, "x") and batch.x is not None and pos_enc is not None:
            batch.x = torch.cat([batch.x, pos_enc], dim=-1)
        if cfg.posenc_KDFS.pass_as_var:
            batch.pe_KDFS = pos_enc
        return batch
