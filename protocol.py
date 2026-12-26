"""Griglie e regole della Tabella 2, condivise da campagna e riepilogo."""

import hashlib
import json
from itertools import product
from pathlib import Path
from typing import NamedTuple

OPERATORS = ("modern", "pyg142")
MODELS = ("gin", "graphsage")
VARIANTS = ("base", "fa")
BENCHMARK = Path(__file__).parent / "configs/benchmark.json"


class DatasetInfo(NamedTuple):
    graphs: int
    features: int
    classes: int
    attributes: int
    validation: int
    test_sizes: tuple[int, ...]


# Dimensioni dei file pubblicati, incluse le diverse numerosità dei fold.
DATASETS = {
    "ENZYMES": DatasetInfo(600, 21, 6, 18, 54, (60,) * 10),
    "NCI1": DatasetInfo(4110, 37, 2, 0, 370, (412,) * 3 + (411,) * 4 + (410,) * 3),
}


def default_operators(dataset):
    return "pyg142" if dataset == "NCI1" else "modern"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_files(spec, root=Path("data")):
    observed = {name: digest(root / name) for name in spec["sha256"]}
    if observed != spec["sha256"]:
        raise ValueError(f"ZIP o split diversi dal benchmark {spec['dataset']}. Verifica gli SHA-256.")
    return observed


def grid(spec, model):
    # L'ultimo asse varia più velocemente, come in config/base.py del fork.
    # L'ordine fa parte del protocollo perché un pareggio favorisce l'ultimo ID.
    axes = spec[model]
    candidates = []
    for values in product(*axes.values()):
        params = dict(zip(axes, values))
        if model == "gin":
            widths = params.pop("hidden_units")
            if len(set(widths)) != 1:
                raise ValueError("Il modello richiede larghezza costante nella stessa GIN.")
            params.update(num_layers=len(widths), hidden_dim=widths[0], benchmark_dropout=True)
        candidates.append({
            "candidate": len(candidates) + 1,
            "batch_size": params.pop("batch_size"),
            "monitor": params.pop("monitor"),
            "params": params,
        })
    return candidates


def protocol(dataset="ENZYMES"):
    if dataset not in DATASETS:
        raise ValueError(f"Dataset sconosciuto: {dataset}")
    spec = json.loads(BENCHMARK.read_text())
    # Stessa griglia e stessi ID. Per NCI1 cambiano solo i due file di ingresso.
    if dataset == "NCI1":
        files = json.loads(BENCHMARK.with_name("nci1.json").read_text())
        spec.update(dataset=files["dataset"], sha256=files["sha256"])
    if (spec["dataset"] != dataset or set(spec["sha256"]) !=
            {f"{dataset}.zip", f"splits/{dataset}_splits.json"}):
        raise ValueError("File di benchmark incoerenti con il dataset.")
    seeds = [spec["selection_seed"], *spec["final_seeds"]]
    if len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError("Servono un seed di selezione e tre seed finali distinti.")
    for name in MODELS:
        spec[name] = grid(spec, name)
    return spec


def groups(spec, model=None, variant=None, folds=None):
    return product([model] if model else MODELS, [variant] if variant else VARIANTS,
                   folds if folds is not None else range(spec["folds"]))


def winner(rows):
    # HoldOutSelector usa <= passando in ordine crescente sugli ID.
    return max(rows, key=lambda row: (row["val_acc"], row["candidate"]))


def run_config(manifest, root, group, candidate, seed):
    model, variant, fold = group
    spec = manifest["protocol"]
    final = seed in spec["final_seeds"]
    return {
        "operators": manifest.get("operators", "modern"),
        "dataset": spec["dataset"], "models": {model: candidate["params"]}, "variants": [variant],
        "fold": fold, "seed": seed, "batch_size": candidate["batch_size"], "shuffle_eval": True,
        "epochs": spec["epochs"], "patience": spec["patience"], "monitor": candidate["monitor"],
        "stage": "assessment" if final else "selection", "candidate": candidate["candidate"],
        "device": manifest["device"], "threads": manifest["threads"], "output_dir": str(root),
        "campaign_id": manifest["campaign_id"],
    }
