"""Verifica e analisi delle due selezioni aggiuntive di GraphSAGE +FA su ENZYMES."""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import torch
from torch_geometric.loader import DataLoader

from campaign_store import completed_runs, read_manifest
from dataset import load_enzymes, load_splits
from protocol import digest
from replicate_graphsage import SEEDS, comparison, final_jobs, final_plan, replica_manifest
from report.verifica_graphsage import CPU, ROOT, replay, verify_campaign, verify_files
from train import build_model
from training import load_checkpoint

STUDY = Path("results/graphsage-fa-replicas")
OUT = Path("results/analisi-repliche-graphsage")
ROOTS = {11: ROOT, **{s: STUDY / f"seed-{s}" for s in SEEDS}}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify_study():
    source, _, original = verify_campaign()
    spec = source["protocol"]
    records, manifests = {11: original}, {11: source}
    for seed in SEEDS:
        folder = ROOTS[seed]
        manifest = read_manifest(folder)
        assert manifest == replica_manifest(source, seed)
        manifests[seed] = manifest
        records[seed] = completed_runs(folder, manifest)
        assert set(records[seed]) == {("graphsage", "fa", f) for f in range(10)}
    plan = final_plan(spec, records)
    assert plan == json.loads((STUDY / "winners.json").read_text())
    for seed in SEEDS:
        assert not final_jobs(spec, plan, seed, records[seed])
    result = comparison(spec, records, plan)
    result["campaigns"] = {str(s): m["campaign_id"] for s, m in manifests.items()}
    assert result == json.loads((STUDY / "comparison.json").read_text())
    for saved, row in zip(read_csv(STUDY / "folds.csv"), result["folds"], strict=True):
        assert saved == {k: str(v) for k, v in row.items()}
    return manifests, result


def compare_control(path, fold, seed):
    """I controlli del 55 simulavano il consumo di casualità del test con indici fittizi."""
    folder = Path("results") / ("ablation" if fold == 3 else f"ablation-fold-{fold}")
    control = folder / "original" / f"seed-{seed}"
    meta = json.loads((control / "run.json").read_text())
    for name in ("best.pt", "epochs.csv"):
        assert digest(control / name) == meta["files"][name]
    epochs = read_csv(path / "metrics.csv")
    for a, b in zip(epochs, read_csv(control / "epochs.csv"), strict=True):
        for key in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc"):
            assert float(a[key]) == float(b[key]), (path, key, a["epoch"])
    a, b = [torch.load(p / "best.pt", map_location=CPU, weights_only=True) for p in (path, control)]
    for key in ("epoch", "model", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    return len(epochs)


@torch.no_grad()
def silent_graphs(path, graphs, train):
    """Osserva l'ingresso di fc2 dopo la ReLU, a pesi del checkpoint fissi."""
    config = json.loads((path / "config.json").read_text())
    model, _, _ = build_model("graphsage", "fa", config["models"]["graphsage"], CPU, operators="pyg142")
    load_checkpoint(model, path / "best.pt", CPU)
    counts = []

    def observe(module, args):
        # Una riga per grafo, una colonna per canale. Un solo zero non basta.
        hidden, = args
        counts.extend((hidden == 0).all(dim=1).tolist())

    loader = DataLoader([graphs[i] for i in train], batch_size=config["batch_size"], shuffle=False)
    with model.fc2.register_forward_pre_hook(observe):
        for batch in loader:
            model(batch)
    assert len(counts) == len(train)
    return sum(counts)


def inspect(manifests, result, graphs, splits):
    winners = {(r["selection_seed"], r["fold"]): r["candidate"] for r in result["folds"]}
    predictions = {s: {} for s in ROOTS}
    checks = Counter()
    selections, finals, baseline = {}, {}, {}
    new_runs = []
    for owner, folder in ROOTS.items():
        rows = read_csv(folder / "experiments.csv")
        if owner in SEEDS:
            new_runs.extend(rows)
        assert len(rows) == len({row["run_dir"] for row in rows})
        assert {folder / r["run_dir"] / "summary.json" for r in rows} == set(folder.rglob("summary.json"))
        for r in rows:
            peak = verify_files(r, manifests[owner], folder)
            f, c, seed = (int(r[k]) for k in ("fold", "candidate", "seed"))
            final = r["stage"] == "assessment"
            if final or (r["variant"] == "fa" and winners[owner, f] == c):
                replay(r, graphs, splits[f], predictions[owner], folder)
                checks["validation"] += 1
                checks["test"] += int(final)
            if r["variant"] == "base":
                if final:
                    baseline[f, seed] = round(60 * float(r["test_acc"]))
                continue
            data = dict(owner=owner, fold=f, candidate=c, seed=seed, peak_pct=100*peak,
                        train_pct=100*float(r["train_acc"]), val_pct=100*float(r["val_acc"]))
            if not final:
                selections[owner, f, c] = data
                continue
            # Un solo checkpoint per (fold, candidato, seed finale), anche se
            # altre selezioni lo usano. Il registro conserva l'origine fisica.
            assert (f, c, seed) not in finals
            path = folder / r["run_dir"]
            data.update(correct=round(60 * float(r["test_acc"])), test_pct=100*float(r["test_acc"]),
                        silent=silent_graphs(path, graphs, splits[f][0]))
            finals[f, c, seed] = data
            if c == 55 and f in (3, 7, 9):
                checks[f"epoche controllo fold {f}"] += compare_control(path, f, seed)
        print(owner, len(rows), "run,", sum(int(r["epochs_run"]) for r in rows), "epoche",
              min(r["started_at"] for r in rows), max(r["finished_at"] for r in rows), flush=True)
    assert (len(selections), len(finals), len(baseline)) == (2160, 75, 30)
    assert checks["validation"] == 135 and checks["test"] == 105
    start = min(datetime.fromisoformat(r["started_at"]) for r in new_runs)
    end = max(datetime.fromisoformat(r["finished_at"]) for r in new_runs)
    print("Nuovi training, epoche e tempo", len(new_runs),
          sum(int(r["epochs_run"]) for r in new_runs), end-start)
    print("Verifiche esatte", dict(checks))
    print("Grafi con ReLU nulla nei 75 checkpoint", Counter(r["silent"] for r in finals.values()))
    return selections, finals, baseline, predictions


def selection_checks(selections, folds):
    """Confronti descrittivi sui soli dati della griglia, a parità di fold e seed."""
    for r in folds:
        seed, f = r["selection_seed"], r["fold"]
        counts = {c: round(selections[seed, f, c]["val_pct"] * 54 / 100) for c in range(1, 73)}
        first, second = sorted(counts.values(), reverse=True)[:2]
        assert counts[r["candidate"]] == first
        r["margin_graphs"] = first - second
        r["tied_ids"] = " ".join(str(c) for c, n in counts.items() if n == first)
    print("Distacco dai secondi in grafi", Counter(r["margin_graphs"] for r in folds))
    for add, avg in ((49, 51), (55, 57)):
        deltas = []
        for s in ROOTS:
            for f in range(10):
                a, b = [selections[s, f, c]["val_pct"] for c in (add, avg)]
                deltas.append(round(b * 54 / 100) - round(a * 54 / 100))
        print(add, avg, "media meno somma in punti", mean(deltas)*100/54,
              "casi migliori, pari, peggiori", sum(d > 0 for d in deltas),
              deltas.count(0), sum(d < 0 for d in deltas))
    for additive in (True, False):
        subset = [r for r in folds if (r["candidate"] in (49, 55)) == additive]
        print("Vittorie di 49 o 55" if additive else "Altre vittorie", len(subset),
              "validation alla selezione e con gli altri due seed",
              mean(r["selected_pct"] for r in subset), mean(r["other_pct"] for r in subset))


def analyze(result, selections, finals, baseline, predictions):
    joined, folds = [], []
    for row in result["folds"]:
        s, f, c = row["selection_seed"], row["fold"], row["candidate"]
        # Il candidato vincitore resta fisso. Sugli altri due seed leggiamo
        # lo score già disponibile per lui nello stesso split, senza riselezionarlo.
        other = mean(selections[u, f, c]["val_pct"] for u in ROOTS if u != s)
        runs = [finals[f, c, k] for k in (21, 22, 23)]
        assert all(r["owner"] == row["finals_from"] for r in runs)
        base_hits = sum(baseline[f, k] for k in (21, 22, 23))
        hits = sum(r["correct"] for r in runs)
        assert round(1.8 * row["test_mean_pct"]) == hits
        folds.append(dict(selection_seed=s, fold=f, candidate=c, owner=row["finals_from"],
                          selected_pct=row["selection_val_pct"], other_pct=other,
                          final_val_pct=mean(r["val_pct"] for r in runs),
                          weak=sum(r["peak_pct"] < 39 for r in runs),
                          correct=hits, base=base_hits, test_pct=hits/1.8, delta_pp=(hits-base_hits)/1.8))
        for r in runs:
            joined.append(dict(selection_seed=s, **r, base=baseline[f, r["seed"]]))

    selection_checks(selections, folds)
    for s in ROOTS:
        group = [r for r in folds if r["selection_seed"] == s]
        rows = [r for r in joined if r["selection_seed"] == s]
        counts = Counter()
        for row in group:
            for key, pred in predictions[11].items():
                if key[0] == row["fold"]:
                    other = predictions[row["owner"]][key]
                    assert other["label"] == pred["label"]
                    counts[pred["base"] == pred["label"], other["fa"] == pred["label"]] += 1
        assert sum(counts.values()) == 1800
        assert counts[False, True] - counts[True, False] == sum(r["correct"]-r["base"] for r in group)
        print(s, "base/+FA corrette", counts)
        for field in ("selected_pct", "other_pct", "final_val_pct", "test_pct", "delta_pp"):
            print(field, mean(r[field] for r in group), pstdev(r[field] for r in group))
        leave_one_out = [mean(r["delta_pp"] for r in group if r["fold"] != f) for f in range(10)]
        print("Omettendo un fold a turno", min(leave_one_out), max(leave_one_out))
        for weak in (True, False):
            sub = [r for r in rows if (r["peak_pct"] < 39) == weak]
            print("Picco <39%", weak, len(sub), "run, successi +FA e base",
                  sum(r["correct"] for r in sub), sum(r["base"] for r in sub))
    OUT.mkdir(exist_ok=True, parents=True)
    save("selezioni.csv", list(selections.values()))
    save("finali-distinti.csv", list(finals.values()))
    save("confronto.csv", joined)
    save("fold.csv", folds)


def main():
    if not __debug__:
        raise RuntimeError("Eseguire senza -O per mantenere attivi gli assert.")
    torch.set_num_threads(1)
    manifests, result = verify_study()
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    for i, graph in enumerate(graphs):
        graph.graph_id = torch.tensor([i], dtype=torch.long)
    analyze(result, *inspect(manifests, result, graphs, load_splits(len(graphs))))


if __name__ == "__main__":
    main()
