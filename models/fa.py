"""Connettività dell'ultimo layer di Alon e Yahav."""


def fully_adjacent_edges(batch):
    """Genera tutte le coppie ordinate interne a ogni grafo, diagonale inclusa."""
    # batch[i] è l'indice del grafo a cui appartiene il nodo i.
    same_graph = batch[:, None] == batch[None, :]
    # nonzero produce una coppia per riga. PyG la vuole per colonna [2, E].
    # contiguous riusa la trasposta se le due righe sono già contigue.
    return same_graph.nonzero().t().contiguous()
