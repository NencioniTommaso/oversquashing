"""Grafi TU e split pubblicati da Errica et al. per ENZYMES e NCI1."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

from data_split import validate_split
from protocol import DATASETS, protocol, verified_files


def _read_tu(dataset, archive_path, cache, force_reload):
    info = DATASETS[dataset]
    raw = cache / dataset / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    fields = ["A", "graph_indicator", "graph_labels", "node_labels"]
    if info.attributes:
        fields.append("node_attributes")
    with ZipFile(archive_path) as archive:
        for field in fields:
            name = f"{dataset}_{field}.txt"
            (raw / name).write_bytes(archive.read(f"{dataset}/{name}"))

    tu = TUDataset(str(cache), dataset, use_node_attr=bool(info.attributes), force_reload=force_reload)
    if (len(tu), tu.num_node_features, tu.num_classes) != (info.graphs, info.features, info.classes):
        raise ValueError(f"Grafi, feature o classi inattesi in {dataset}.")
    graphs = []
    for graph in tu:
        # PyG mette gli attributi prima del tipo one-hot, Errica dopo. In
        # NCI1 x è già [nodi, 37] one-hot. Conserviamo anche i nodi isolati.
        if info.attributes:
            n = info.attributes
            graph.x = torch.cat([graph.x[:, n:], graph.x[:, :n]], dim=1)
        graphs.append(graph)
    return graphs


def load_dataset(dataset, root=Path("data"), *, force_reload=False):
    if dataset not in DATASETS:
        raise ValueError(f"Dataset sconosciuto: {dataset}")
    path = root / f"{dataset}.zip"
    if force_reload:
        # Due campagne simultanee non devono scrivere la stessa cache PyG.
        with TemporaryDirectory() as tmp:
            return _read_tu(dataset, path, Path(tmp), True)
    return _read_tu(dataset, path, root, False)


def load_enzymes(root=Path("data"), *, force_reload=False):
    return load_dataset("ENZYMES", root, force_reload=force_reload)


def load_splits(num_graphs, root=Path("data"), *, dataset="ENZYMES"):
    info = DATASETS[dataset]
    path = root / "splits" / f"{dataset}_splits.json"
    folds = json.loads(path.read_text())
    splits = []
    test_indices = []
    if num_graphs != info.graphs or len(folds) != len(info.test_sizes):
        raise ValueError(f"Numero di grafi o fold errato per {dataset}.")
    for fold, test_size in zip(folds, info.test_sizes, strict=True):
        # Nel protocollo holdout c'è una sola suddivisione interna.
        selection, = fold["model_selection"]
        split = (selection["train"], selection["validation"], fold["test"])
        validate_split(*split, num_graphs)
        if len(split[1]) != info.validation or len(split[2]) != test_size:
            raise ValueError(f"Dimensioni del fold {len(splits)} diverse dagli split di {dataset}.")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="ENZYMES")
    dataset = parser.parse_args().dataset
    verified_files(protocol(dataset))
    graphs = load_dataset(dataset, force_reload=True)
    splits = load_splits(len(graphs), dataset=dataset)
    print(dataset, "| SHA-256 verificati | dimensioni dei fold", sorted({tuple(map(len, s)) for s in splits}))
    print("Grafi:", len(graphs), "Primo grafo:", graphs[0])
    print("Fold:", len(splits), "Train, validation, test:", list(map(len, splits[0])))
    torch.manual_seed(11)
    train_loader, _, _ = make_loaders(graphs, splits[0])
    print("Primo batch di training:", next(iter(train_loader)))
