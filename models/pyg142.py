"""Semantica PyG 1.4.2 per batch omogenei ENZYMES con archi non pesati.

Riferimenti in README. Le riduzioni seguono torch_scatter 2.0.4 su CPU.
Il runtime resta quello installato, anche quando si usa CUDA.
"""

import math

import torch
from torch import nn
from torch_geometric.nn import GINConv
from torch_geometric.utils import add_remaining_self_loops, remove_self_loops, scatter


def first_max(values, group, size):
    """Massimo per gruppo e feature. Il primo massimo riceve tutto il gradiente."""
    # values [righe, feature], group [righe]. expand_as condivide gli ID
    # fra colonne. Ogni riga rappresenta un messaggio o un nodo nel pooling.
    with torch.no_grad():
        index = group[:, None].expand_as(values)
        maxima = values.new_full((size, values.size(1)), -torch.inf)
        maxima.scatter_reduce_(0, index, values, reduce="amax")
        tied = values == maxima.index_select(0, group)

        # torch_scatter CPU aggiornava l'argomento solo per un valore maggiore.
        # Fra i massimi prendiamo l'indice di riga minore, non l'ID del nodo.
        count = values.size(0)
        rows = torch.arange(count, device=values.device)[:, None]
        first = group.new_full(maxima.shape, count)
        first.scatter_reduce_(0, index, torch.where(tied, rows, count), reduce="amin")

    # gather è fuori da no_grad. Usare amax direttamente nel backward
    # dividerebbe il gradiente tra i pari merito. La riga in coda vale per
    # gruppi vuoti. PyG 1.4.2 azzerava inoltre massimi minori di -10000.
    padded = torch.cat((values, values.new_zeros(1, values.size(1))))
    result = padded.gather(0, first)
    return result.masked_fill(result < -10000, 0)


def global_max_pool_142(x, batch):
    return first_max(x, batch, int(batch.max()) + 1)


class SAGEConv142(nn.Module):
    """Una matrice condivisa, proiezione prima dell'aggregazione e bias dopo."""

    def __init__(self, in_channels, out_channels, aggr):
        super().__init__()
        self.aggr = aggr
        # Nel sorgente l'ordine degli assi è [input, output], opposto a Linear.
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.weight.size(0))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, edge_index):
        # Come nella 1.4.2 rimuoviamo i loop esistenti e mettiamo una sola
        # diagonale in coda. Anche l'ordine conta per i pareggi con max.
        n = x.size(0)
        edges, _ = add_remaining_self_loops(edge_index, num_nodes=n)
        src, dst = edges
        messages = (x @ self.weight).index_select(0, src)
        if self.aggr == "max":
            out = first_max(messages, dst, n)
        else:
            out = scatter(messages, dst, dim=0, dim_size=n, reduce=self.aggr)
        return out + self.bias


class GINConv142(GINConv):
    """Il self-loop non partecipa alla somma. Resta il termine (1 + eps) * x."""

    def forward(self, x, edge_index):
        edges, _ = remove_self_loops(edge_index)
        # GINConv moderna conserva MLP, inizializzazione, eps e numero di nodi
        # anche se, tolti i loop, qualche nodo non riceve alcun messaggio.
        return super().forward(x, edges)
