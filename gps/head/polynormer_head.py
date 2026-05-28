import torch.nn as nn

import torch_geometric.graphgym.register as register
from torch_geometric.graphgym import cfg
from torch_geometric.graphgym.register import register_head


@register_head("polynormer")
class PolynormerHead(nn.Module):
    def __init__(self, dim_in, dim_out, L=2):
        super().__init__()
        self.pooling_fun = register.pooling_dict[cfg.model.graph_pooling]
        self.L = L

        self.pred_local = nn.Linear(dim_in, dim_out)

        list_FC = [
            nn.Linear(dim_in // 2**l, dim_in // 2 ** (l + 1), bias=True)
            for l in range(L)
        ]
        list_FC.append(nn.Linear(dim_in // 2**L, dim_out, bias=True))
        self.pred_global = nn.ModuleList(list_FC)

        self._global = True
        self.activation = register.act_dict[cfg.gnn.act]()

    def _apply_index(self, batch):
        return batch.graph_feature, batch.y

    def forward(self, batch):
        has_batch = hasattr(batch, "batch") and batch.batch is not None
        h = self.pooling_fun(batch.x, batch.batch) if has_batch else batch.x

        if self._global:
            for l in range(self.L):
                h = self.pred_global[l](h)
                h = self.activation(h)
            h = self.pred_global[self.L](h)
        else:
            h = self.pred_local(h)

        batch.graph_feature = h
        return self._apply_index(batch)
