"""Caricamento di ENZYMES e degli split pubblicati da Errica et al."""

import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

from data_split import validate_split


def load_enzymes(root=Path("data"), *, force_reload=False):
    # PyG cerca i file TU in ENZYMES/raw. Usiamo lo ZIP già scaricato.
    raw = root / "ENZYMES" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with ZipFile(root / "ENZYMES.zip") as archive:
        for field in ("A", "graph_indicator", "graph_labels", "node_labels", "node_attributes"):
            name = f"ENZYMES_{field}.txt"
            (raw / name).write_bytes(archive.read(f"ENZYMES/{name}"))

    dataset = TUDataset(str(root), "ENZYMES", use_node_attr=True, force_reload=force_reload)
    # PyG mette prima i 18 attributi. Errica mette prima le 3 colonne one-hot.
    graphs = []
    for graph in dataset:
        graph.x = torch.cat([graph.x[:, 18:], graph.x[:, :18]], dim=1)
        graphs.append(graph)
    return graphs


def load_splits(num_graphs, root=Path("data")):
    path = root / "splits" / "ENZYMES_splits.json"
    folds = json.loads(path.read_text())
    splits = []
    test_indices = []
    for fold in folds:
        # Nel protocollo holdout c'è una sola suddivisione interna.
        selection, = fold["model_selection"]
        split = (selection["train"], selection["validation"], fold["test"])
        validate_split(*split, num_graphs)
        splits.append(split)
        test_indices.extend(fold["test"])

    if len(splits) != 10 or sorted(test_indices) != list(range(num_graphs)):
        raise ValueError("Nei 10 fold ogni grafo deve comparire una volta nel test.")
    return splits


class BenchmarkSampler(torch.utils.data.Sampler):
    """Come in Errica, randperm usa direttamente il generatore globale di torch."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(torch.randperm(self.size).tolist())


def make_loaders(graphs, split, batch_size=32, *, shuffle_eval=True, benchmark=False):
    if benchmark:
        # Il sampler esplicito sostituisce shuffle=True su tutti e tre gli insiemi.
        return tuple(DataLoader([graphs[i] for i in ids], batch_size=batch_size,
                                sampler=BenchmarkSampler(len(ids))) for ids in split)
    train, validation, test = split
    # Come nel benchmark, mescoliamo i grafi dentro ciascuno split.
    # shuffle_eval=False ripristina l'ordine fisso del primo pilot in valutazione.
    return (
        DataLoader([graphs[i] for i in train], batch_size=batch_size, shuffle=True),
        DataLoader([graphs[i] for i in validation], batch_size=batch_size, shuffle=shuffle_eval),
        DataLoader([graphs[i] for i in test], batch_size=batch_size, shuffle=shuffle_eval),
    )


if __name__ == "__main__":
    graphs = load_enzymes()
    splits = load_splits(len(graphs))
    print("Grafi:", len(graphs), "Primo grafo:", graphs[0])
    print("Fold:", len(splits), "Train, validation, test:", list(map(len, splits[0])))
    torch.manual_seed(11)
    train_loader, _, _ = make_loaders(graphs, splits[0])
    print("Primo batch di training:", next(iter(train_loader)))
