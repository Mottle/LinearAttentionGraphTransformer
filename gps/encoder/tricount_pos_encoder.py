import torch.nn as nn

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_node_encoder


@register_node_encoder("TriCount")
class TriCountNodeEncoder(nn.Module):
    """Triangle count node encoder.

    Reads precomputed `batch.pestat_TriCount` (N, 1) and projects to `dim_pe`.
    """

    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        pecfg = cfg.posenc_TriCount
        dim_pe = pecfg.dim_pe
        model_type = pecfg.model.lower()
        self.pass_as_var = pecfg.pass_as_var
        self.expand_x = expand_x and dim_emb - dim_pe > 0

        if self.expand_x:
            dim_in = cfg.share.dim_in
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)

        if model_type == "linear":
            self.encoder = nn.Linear(1, dim_pe)
        elif model_type == "mlp":
            self.encoder = nn.Sequential(
                nn.Linear(1, dim_pe * 2),
                nn.ReLU(),
                nn.Linear(dim_pe * 2, dim_pe),
            )
        else:
            raise ValueError(
                f"TriCountNodeEncoder: Does not support '{model_type}' encoder model."
            )

    def forward(self, batch):
        raw = getattr(batch, "pestat_TriCount", None)
        if raw is None:
            raise ValueError(
                "Precomputed 'pestat_TriCount' is required for TriCountNodeEncoder"
            )
        pos_enc = self.encoder(raw)
        if self.expand_x:
            h = self.linear_x(batch.x)
        else:
            h = batch.x
        batch.x = torch.cat((h, pos_enc), 1)
        if self.pass_as_var:
            batch.pe_TriCount = pos_enc
        return batch
