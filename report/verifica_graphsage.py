"""Verifica della campagna GraphSAGE pyg142 dai log e dai pesi di logos."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import torch
from torch.utils.data import DataLoader
from torch_geometric.utils import to_networkx

import campaign_store
from dataset import BenchmarkSampler, load_enzymes, load_splits, make_loaders
from experiment_log import COLUMNS, registry_row
from summarize import summarize
from train import build_model
from training import evaluate, load_checkpoint

ROOT = Path("results/graphsage-pyg142")
CPU = torch.device("cpu")


def verify_campaign():
    saved = campaign_store.read_manifest(ROOT)
    local = campaign_store.new_manifest(CPU, 1, "pyg142")
    assert campaign_store.compatible_sources(saved, local)
    for key in ("protocol", "operators", "data", "threads", "device"):
        assert local[key] == saved[key], key
    spec = saved["protocol"]
    records = campaign_store.completed_runs(ROOT, saved)
    result = summarize(spec, records, "graphsage")
    result.update(campaign_id=saved["campaign_id"], operators="pyg142")
    winners = {}
    for fold in result["folds"]:
        fold["operators"] = "pyg142"
        variant, f, cid = fold["variant"], fold["fold"], fold["candidate"]
        table = records["graphsage", variant, f]
        expected = {(c["candidate"], spec["selection_seed"]) for c in spec["graphsage"]}
        assert set(table) == expected | {(cid, s) for s in spec["final_seeds"]}
        selected = table[cid, spec["selection_seed"]]
        path = ROOT / "winners" / "graphsage" / variant / f"fold-{f}.json"
        assert json.loads(path.read_text()) == dict(
            config=spec["graphsage"][cid-1], val_acc=selected["val_acc"],
            best_epoch=selected["best_epoch"], operators="pyg142", campaign_id=saved["campaign_id"])
        winners[variant, f] = cid
    assert result == json.loads((ROOT / "table2-graphsage.json").read_text())
    with (ROOT / "table2-graphsage-folds.csv").open(newline="") as stream:
        for record, row in zip(result["folds"], csv.DictReader(stream), strict=True):
            assert row == {k: str(v) for k, v in record.items()}
    return saved, winners, records


def verify_files(row, manifest, root=ROOT):
    path = root / row["run_dir"]
    record = registry_row(path / "summary.json", root)
    assert all(row[k] == str(record.get(k, "")) for k in COLUMNS), path
    env = json.loads((path / "environment.json").read_text())
    assert all(env[k] == v for k, v in manifest["versions"].items()), path
    assert (path / "experiment.log").is_file() and record["status"] == "COMPLETED"
    cp = torch.load(path / "best.pt", map_location=CPU, weights_only=True)
    spec = manifest["protocol"]
    lr = spec["graphsage"][record["candidate"]-1]["params"]["learning_rate"]
    assert cp["epoch"] == record["best_epoch"] and cp["scheduler"] is None, path
    assert record["epochs_run"] == min(spec["epochs"], cp["epoch"] + spec["patience"]), path
    assert cp["operators"] == manifest["operators"]
    assert all(torch.isfinite(t).all() for t in cp["model"].values()), path
    for state in cp["optimizer"]["state"].values():
        assert all(torch.isfinite(t).all() for t in state.values() if torch.is_tensor(t)), path
    if row["stage"] == "selection":
        assert "test_acc" not in cp and "test_loss" not in cp
    peak = 0.
    with (path / "metrics.csv").open(newline="") as stream:
        for i, epoch in enumerate(csv.DictReader(stream), 1):
            peak = max(peak, float(epoch["train_acc"]))
            assert int(epoch["epoch"]) == i and float(epoch["lr"]) == lr, path
            assert all(math.isfinite(float(x)) for x in epoch.values()), path
            assert all(0 <= float(epoch[k]) <= 1 for k in ("train_acc", "val_acc")), path
            if i == cp["epoch"]:
                for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
                    assert float(epoch[k]) == cp[k] == record[k], (path, k)
    assert i == record["epochs_run"], path
    return peak


def replay(row, graphs, split, predictions, root=ROOT):
    path = root / row["run_dir"]
    config = json.loads((path / "config.json").read_text())
    variant, seed = row["variant"], int(row["seed"])
    torch.manual_seed(seed)
    model, _, _ = build_model("graphsage", variant, config["models"]["graphsage"], CPU,
                              operators="pyg142")
    cp = load_checkpoint(model, path / "best.pt", CPU)
    _, val_loader, test_loader = make_loaders(graphs, split, config["batch_size"], benchmark=True)
    # GraphSAGE non ha dropout. Qui basta raggiungere il primo indice di ogni
    # loader, poiché BenchmarkSampler crea tutta la permutazione in un solo passo.
    train, val, test = split
    final = row["stage"] == "assessment"
    phases = (train, test, val) if final else (train, val)
    dummy = [DataLoader(range(len(ids)), sampler=BenchmarkSampler(len(ids))) for ids in phases]
    for _ in range(cp["epoch"] - 1):
        for loader in dummy:
            next(iter(loader))
    next(iter(dummy[0]))
    if final:
        # Un hook sul forward archiviato consente di allineare i grafi anche
        # quando i due checkpoint provengono da epoche con permutazioni diverse.
        def observe(module, args, logits):
            batch, = args
            for index, label, pred in zip(batch.graph_id.tolist(), batch.y.tolist(),
                                          logits.argmax(dim=1).tolist(), strict=True):
                key = int(row["fold"]), seed, index
                item = predictions.setdefault(key, {"label": label})
                assert item["label"] == label and variant not in item
                item[variant] = pred

        with model.register_forward_hook(observe):
            assert evaluate(model, test_loader, CPU) == (cp["test_loss"], cp["test_acc"]), path
        hits = sum(predictions[int(row["fold"]), seed, i][variant] == int(graphs[i].y) for i in test)
        assert hits == round(len(test) * cp["test_acc"])
    assert evaluate(model, val_loader, CPU) == (cp["val_loss"], cp["val_acc"]), path


def coverage(graphs, splits, manifest, winners):
    """Confronta diametro e profondità della base scelta sul fold esterno."""
    counts = Counter()
    grid = manifest["protocol"]["graphsage"]
    for fold, (_, _, test) in enumerate(splits):
        layers = grid[winners["base", fold] - 1]["params"]["num_layers"]
        for i in test:
            data = graphs[i]
            assert data.is_undirected()
            graph = to_networkx(data, to_undirected=True)
            # Anche i nodi isolati contano. Il diametro globale non è finito
            # su un grafo disconnesso, che teniamo perciò in una terza categoria.
            assert graph.number_of_nodes() == data.num_nodes
            if not nx.is_connected(graph):
                counts["disconnesso"] += 1
            elif nx.diameter(graph) <= layers:
                counts["entro L"] += 1
            else:
                counts["oltre L"] += 1
    print("Raggiungibilità nella base, ogni grafo contato una volta", counts)


def main():
    if not __debug__:
        raise RuntimeError("Eseguire senza -O per mantenere attivi gli assert.")
    torch.set_num_threads(1)
    manifest, winners, _ = verify_campaign()
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    splits = load_splits(len(graphs))
    coverage(graphs, splits, manifest, winners)
    for i, graph in enumerate(graphs):
        graph.graph_id = torch.tensor([i], dtype=torch.long)
    with (ROOT / "experiments.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1500 and len(winners) == 20
    assert {ROOT / r["run_dir"] / "summary.json" for r in rows} == set(ROOT.rglob("summary.json"))
    predictions = {}
    checks = Counter()
    for r in rows:
        verify_files(r, manifest)
        fold = int(r["fold"])
        if int(r["candidate"]) == winners[r["variant"], fold]:
            replay(r, graphs, splits[fold], predictions)
            checks[r["stage"]] += 1
    assert checks == {"selection": 20, "assessment": 60}
    assert len(predictions) == 1800
    print(len(rows), "training verificati,", sum(int(r["epochs_run"]) for r in rows), "epoche")
    print("Corrispondenza esatta per 80 valutazioni di validation e 60 di test.")
    output = Path(__file__).parent / "build" / "verifica-graphsage.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "seed", "graph_id", "label", "base", "fa"])
        for key, item in sorted(predictions.items()):
            writer.writerow([*key, item["label"], item["base"], item["fa"]])
    print("Risposte corrette (base, FA)", Counter(
        (r["base"] == r["label"], r["fa"] == r["label"]) for r in predictions.values()))
    net = Counter()
    for (_, _, graph_id), item in predictions.items():
        net[graph_id] += int(item["fa"] == item["label"]) - int(item["base"] == item["label"])
    assert len(net) == len(graphs)
    print("Differenza di risposte corrette per grafo sui tre seed", Counter(net.values()))


if __name__ == "__main__":
    main()
