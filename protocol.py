"""Griglie e regole del benchmark ENZYMES, condivise da campagna e riepilogo."""

import hashlib
import json
from itertools import product
from pathlib import Path

OPERATORS = ("modern", "pyg142")
MODELS = ("gin", "graphsage")
VARIANTS = ("base", "fa")
BENCHMARK = Path(__file__).parent / "configs/benchmark.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def protocol():
    spec = json.loads(BENCHMARK.read_text())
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
