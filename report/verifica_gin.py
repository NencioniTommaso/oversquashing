"""Ricontrolla i checkpoint GIN della relazione su CPU, senza riaddestrare."""
import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import dropout
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

import campaign_store
from dataset import BenchmarkSampler, load_enzymes, load_splits, make_loaders
from experiment_log import COLUMNS, registry_row
from models.fa import fully_adjacent_edges
from summarize import summarize
from train import build_model
from training import evaluate, load_checkpoint

ROOT = Path("results/gin-pyg142")
CPU = torch.device("cpu")


def verify_artifacts(row, root=ROOT):
    """Confronta l'indice con il log e verifica anche i checkpoint di selezione."""
    path = root / row["run_dir"]
    record = registry_row(path / "summary.json", root)
    assert all(row[k] == str(record.get(k, "")) for k in COLUMNS), path
    best = torch.load(path / "best.pt", map_location=CPU, weights_only=True)
    assert best["epoch"] == record["best_epoch"] == best["scheduler"]["last_epoch"], path
    assert all(torch.isfinite(t).all() for t in best["model"].values()), path
    for state in best["optimizer"]["state"].values():
        assert all(torch.isfinite(t).all() for t in state.values() if torch.is_tensor(t)), path
    with (path / "metrics.csv").open(newline="") as stream:
        for i, epoch in enumerate(csv.DictReader(stream), 1):
            assert i == int(epoch["epoch"]) and all(math.isfinite(float(x)) for x in epoch.values()), path
            # Il learning rate è quello usato prima del passo di StepLR a fine epoca.
            assert float(epoch["lr"]) == .01 * .5 ** ((i - 1) // 50), path
            assert all(0 <= float(epoch[k]) <= 1 for k in ("train_acc", "val_acc")), path
            if i == best["epoch"]:
                for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
                    assert float(epoch[key]) == best[key] == record[key], (path, key)
    assert i == record["epochs_run"], path


def verify_campaign():
    manifest = campaign_store.read_manifest(ROOT)
    local = campaign_store.new_manifest(CPU, 1, "pyg142")
    # La patch di Python su logos differisce da quella locale.
    assert campaign_store.compatible_sources(manifest, local)
    for key in ("protocol", "operators", "data", "threads", "device"):
        assert manifest[key] == local[key], key
    done = campaign_store.completed_runs(ROOT, manifest)
    spec = manifest["protocol"]
    result = summarize(spec, done, "gin")
    result.update(campaign_id=manifest["campaign_id"], operators="pyg142")
    for fold in result["folds"]:
        fold["operators"] = "pyg142"
    assert result == json.loads((ROOT / "table2-gin.json").read_text())
    assert len(done) == 20 and sum(map(len, done.values())) == 2620
    return {(r["variant"], r["fold"]): r["candidate"] for r in result["folds"]}


def advance_rng(epoch, split, batch_size, heads, p, final):
    """Ricostruisce lo stato prima del primo loader di valutazione dell'epoca."""
    train, val, test = split
    phases = (train, test, val) if final else (train, val)
    # La creazione dell'iteratore consuma un seed, il sampler una permutazione.
    # Bastano gli indici. I valori dei logit non influenzano le maschere.
    loaders = [DataLoader(range(len(ids)), batch_size=batch_size, collate_fn=list,
                          sampler=BenchmarkSampler(len(ids))) for ids in phases]
    dummy = torch.ones(batch_size, 6)
    for step in range(1, epoch + 1):
        for phase, loader in enumerate(loaders):
            if step == epoch and phase > 0:
                return
            for ids in loader:
                # In training c'è una maschera per testa. In eval solo al livello 0.
                for _ in range(heads if phase == 0 else 1):
                    dropout(dummy[:len(ids)], p=p, training=True)


@torch.no_grad()
def probe_validation(model, graphs, ids, batch_size):
    """Media esatta sul dropout iniziale e controllo degli archi, solo su validation."""
    p = model.dropout.p
    assert not model.training and model.benchmark_dropout and p in (0., .5)
    masks = torch.tensor(list(product([0., 2.], repeat=6))) if p else torch.ones(1, 6)
    correct, changed = 0., 0
    for offset in range(0, len(ids), batch_size):
        batch = Batch.from_data_list([graphs[i] for i in ids[offset:offset + batch_size]])
        x = model.encoder(batch.x)
        initial = model.pool(model.heads[0](x), batch.batch)
        # [maschere, grafi, classi]. Per linearità dell'attesa possiamo mediare
        # su 64 maschere per grafo senza enumerare i prodotti fra grafi.
        logits = initial[None, :, :] * masks[:, None, :]
        for level, conv in enumerate(model.convs, 1):
            edges = batch.edge_index
            if model.use_fa and level == len(model.convs):
                edges = fully_adjacent_edges(batch.batch)
            x = conv(x, edges)
            logits += model.heads[level](model.pool(x, batch.batch))
        correct += (logits.argmax(-1) == batch.y).double().mean(0).sum().item()

        # La media dei logit coincide con il forward senza dropout. Questa
        # identità non vale per l'accuracy, poiché argmax non è lineare.
        model.benchmark_dropout = False
        reference = model(batch)
        model.benchmark_dropout = True
        torch.testing.assert_close(logits.mean(0), reference, atol=1e-4, rtol=1e-5)
        state = torch.get_rng_state()
        original = model(batch)
        batch.edge_index = torch.empty((2, 0), dtype=torch.long)
        torch.set_rng_state(state)
        changed += (original != model(batch)).any(dim=1).sum().item()
    if model.use_fa and len(model.convs) == 1:
        assert changed == 0
    return 100 * correct / len(ids), changed


def verify_run(row, graphs, split, root=ROOT):
    path = root / row["run_dir"]
    config = json.loads((path / "config.json").read_text())
    params, bs = config["models"]["gin"], config["batch_size"]
    variant, seed = row["variant"], int(row["seed"])
    torch.manual_seed(seed)
    model, _, _ = build_model("gin", variant, params, CPU, operators="pyg142")
    checkpoint = load_checkpoint(model, path / "best.pt", CPU)
    _, val, test = make_loaders(graphs, split, bs, benchmark=True)
    final = row["stage"] == "assessment"
    advance_rng(checkpoint["epoch"], split, bs, len(model.heads), model.dropout.p, final)
    # Le misure di test archiviate sono solo ricontrollate, con le maschere originali.
    if final:
        assert evaluate(model, test, CPU) == (checkpoint["test_loss"], checkpoint["test_acc"]), path
    assert evaluate(model, val, CPU) == (checkpoint["val_loss"], checkpoint["val_acc"]), path
    expected, changed = probe_validation(model, graphs, split[1], bs)
    return dict(variant=variant, fold=int(row["fold"]), candidate=int(row["candidate"]),
                seed=seed, layers=len(model.convs), dropout=model.dropout.p,
                val_pct=100 * checkpoint["val_acc"], expected_val_pct=expected,
                graphs_with_changed_logits=changed)


def verify_sum(root, graphs, splits):
    """Ricostruisce le valutazioni dei soli riaddestramenti aggiuntivi."""
    study = json.loads((root / "study.json").read_text())
    study_id = study.pop("campaign_id")
    assert campaign_store.fingerprint(study) == study_id
    assert study["parent"] == campaign_store.read_manifest(ROOT)["campaign_id"]
    expected = {(r["fold"], r["candidate"], seed) for r in study["plan"]
                if not r["reuse"] for seed in study["protocol"]["final_seeds"]}
    reports = []
    with (root / "experiments.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "COMPLETED":
                continue
            assert row["campaign_id"] == study_id and row["stage"] == "assessment"
            fold, cid, seed = (int(row[k]) for k in ("fold", "candidate", "seed"))
            assert row["variant"] == "base" and row["model"] == "gin"
            assert study["protocol"]["gin"][cid-1]["params"]["pooling"] == "sum"
            expected.remove((fold, cid, seed))
            verify_artifacts(row, root)
            reports.append(verify_run(row, graphs, splits[fold], root))
    assert not expected, expected
    print(len(reports), "checkpoint aggiuntivi, loss e accuracy esatte su validation e test.")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sum-only", action="store_true", help="Verifica il controllo con sola somma")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Questa verifica richiede gli assert. Eseguire senza -O.")
    torch.set_num_threads(1)
    # Una cache temporanea rende la lettura indipendente dai file PyG già processati.
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    splits = load_splits(len(graphs))
    if args.sum_only:
        reports = verify_sum(Path("results/gin-base-sum-pyg142"), graphs, splits)
        save_reports(reports, "verifica-gin-sum.csv")
        return
    winners = verify_campaign()
    reports = []
    with (ROOT / "experiments.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2620
    assert {ROOT / r["run_dir"] / "summary.json" for r in rows} == set(ROOT.rglob("summary.json"))
    for row in rows:
        verify_artifacts(row)
        fold = int(row["fold"])
        if int(row["candidate"]) == winners[row["variant"], fold]:
            reports.append(verify_run(row, graphs, splits[fold]))
    print(len(rows), "training verificati,", sum(int(r["epochs_run"]) for r in rows), "epoche.")
    assert len(reports) == 80
    assert {(r["variant"], r["fold"], r["seed"]) for r in reports} == {
        (v, f, s) for v, f in winners for s in (11, 21, 22, 23)}
    print("Corrispondenza esatta per 80 valutazioni di validation e 60 di test.")
    for v in ("base", "fa"):
        group = [r for r in reports if r["variant"] == v]
        selected = [r for r in group if r["seed"] == 11 and r["dropout"] == .5]
        print(v, "validation con dropout 0,5 al seed 11, registrata e attesa",
              *(round(mean(r[key] for r in selected), 3) for key in ("val_pct", "expected_val_pct")))
        for depth in (1, 2, 4):
            counts = [r["graphs_with_changed_logits"] for r in group
                      if r["layers"] == depth and r["seed"] != 11]
            print(v, depth, "strati, logit cambiati senza archi", sum(counts), "su", 54 * len(counts))
    save_reports(reports, "verifica-gin.csv")


def save_reports(reports, name):
    if not reports:
        return
    output = Path(__file__).parent / "build" / name
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=reports[0].keys())
        writer.writeheader()
        writer.writerows(reports)


if __name__ == "__main__":
    main()
