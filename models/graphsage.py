"""GraphSAGE adattato alla classificazione di grafi nel benchmark di Errica."""

import torch
from torch import nn
from torch_geometric.nn import SAGEConv, global_max_pool

from protocol import OPERATORS
from .fa import fully_adjacent_edges
from .pyg142 import SAGEConv142, global_max_pool_142


class GraphSAGE(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3,
                 aggregation="mean", use_fa=False, operators="modern"):
        super().__init__()
        if operators not in OPERATORS:
            raise ValueError(f"Operatori sconosciuti: {operators}")
        self.operators = operators
        if num_layers < 1:
            raise ValueError("Serve almeno una convoluzione GraphSAGE.")
        if aggregation not in ("mean", "add", "max"):
            raise ValueError("L'aggregazione di GraphSAGE deve essere mean, add o max.")

        self.use_fa = use_fa
        # Il benchmark usa la stessa proiezione dopo ogni layer solo con max.
        self.fc_max = nn.Linear(hidden_dim, hidden_dim) if aggregation == "max" else None
        conv_type = SAGEConv142 if operators == "pyg142" else SAGEConv
        self.pool = global_max_pool_142 if operators == "pyg142" else global_max_pool
        self.convs = nn.ModuleList()
        for level in range(num_layers):
            in_channels = input_dim if level == 0 else hidden_dim
            self.convs.append(conv_type(in_channels, hidden_dim, aggr=aggregation))

        self.fc1 = nn.Linear(num_layers * hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x = data.x
        levels = []
        for level, conv in enumerate(self.convs, start=1):
            edges = data.edge_index
            if self.use_fa and level == len(self.convs):
                edges = fully_adjacent_edges(data.batch)
            x = conv(x, edges)
            if self.fc_max is not None:
                x = torch.relu(self.fc_max(x))
            levels.append(x)

        # Ogni nodo conserva le rappresentazioni di tutte le profondità.
        node_features = torch.cat(levels, dim=1)
        graph_features = self.pool(node_features, data.batch)
        return self.fc2(torch.relu(self.fc1(graph_features)))
