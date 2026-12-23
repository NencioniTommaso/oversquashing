"""GIN per classificazione di grafi secondo Errica et al. e Alon e Yahav."""

import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool

from protocol import OPERATORS
from .fa import fully_adjacent_edges
from .pyg142 import GINConv142


def _mlp(input_dim, hidden_dim):
    """Due trasformazioni lineari, ciascuna seguita da BatchNorm e ReLU."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
    )


class GIN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=4,
                 train_eps=False, pooling="sum", dropout=0.0, use_fa=False,
                 benchmark_dropout=False, operators="modern"):
        super().__init__()
        if operators not in OPERATORS:
            raise ValueError(f"Operatori sconosciuti: {operators}")
        self.operators = operators
        if num_layers < 1:
            raise ValueError("Serve almeno una convoluzione GIN.")
        if pooling not in ("sum", "mean"):
            raise ValueError("Il pooling di GIN deve essere sum o mean.")

        self.use_fa = use_fa
        self.pool = global_add_pool if pooling == "sum" else global_mean_pool
        self.dropout = nn.Dropout(dropout)
        self.benchmark_dropout = benchmark_dropout

        # Il livello 0 trasforma ogni nodo senza scambiare messaggi.
        self.encoder = _mlp(input_dim, hidden_dim)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, output_dim)])
        conv_type = GINConv142 if operators == "pyg142" else GINConv
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = _mlp(hidden_dim, hidden_dim)
            self.convs.append(conv_type(mlp, train_eps=train_eps))
            self.heads.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, data):
        x = self.encoder(data.x)
        # Con pooling sum, solo al livello 0 il bias si somma una volta per nodo.
        initial = self.pool(self.heads[0](x), data.batch)
        # Il fork omette training=self.training solo qui. A p > 0 rende casuale
        # anche la valutazione. Nel pilot rimane la convenzione standard di PyTorch.
        logits = F.dropout(initial, p=self.dropout.p, training=self.training or self.benchmark_dropout)

        for level, conv in enumerate(self.convs, start=1):
            edges = data.edge_index
            if self.use_fa and level == len(self.convs):
                edges = fully_adjacent_edges(data.batch)
            x = conv(x, edges)
            graph_features = self.pool(x, data.batch)
            logits = logits + self.dropout(self.heads[level](graph_features))
        return logits
