"""Audit in sola lettura dei nove incroci sul fold 9. Nessuna valutazione sul test."""

import csv
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from campaign_store import artifact_hashes, compatible_enzymes_file, compatible_sources
from dataset import load_enzymes, load_splits
from diagnose_gradients import norm, vector
from seed_study import (CPU, FOLD, OUTPUT, SEEDS, loader, location, new_model, prepare,
                        read_study, reference, summarize)
from training import evaluate

OUT = Path("results/analisi-incrocio-graphsage")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def verify_study_inputs(study, expected):
    # La CPU locale, i flag MKL e la patch di Python possono differire da logos.
    for key in expected.keys() - {"campaign", "cpu", "flags", "study_id", "scripts"}:
        assert study[key] == expected[key], key
    assert study["scripts"].keys() == expected["scripts"].keys()
    for name, old_hash in study["scripts"].items():
        assert compatible_enzymes_file(name, old_hash, expected["scripts"][name]), name
    old, local = study["campaign"], expected["campaign"]
    assert compatible_sources(old, local)
    for key in ("protocol", "operators", "threads", "device", "data"):
        assert old[key] == local[key], key
    for key in ("torch", "pyg", "numpy"):
        assert old["versions"][key] == local["versions"][key], key


def verify(tmp, split):
    study = read_study(OUTPUT)
    expected, controls = prepare(CPU, 1000, split)
    verify_study_inputs(study, expected)
    torch.testing.assert_close(load(OUTPUT / "controls.pt"), controls, rtol=0, atol=0)
    # summarize ricontrolla i digest e i prefissi delle permutazioni di ogni epoca.
    # I nuovi file di sintesi si scrivono nella directory temporanea.
    for name in ("controls.pt", *(f"init-{i}" for i in SEEDS)):
        (tmp / name).symlink_to((OUTPUT / name).resolve())
    summary = summarize(tmp, study)
    # Le chiavi intere delle matrici sono stringhe nel JSON su disco.
    assert json.loads((tmp / "summary.json").read_text()) == json.loads((OUTPUT / "summary.json").read_text())
    assert read(tmp / "summary.csv") == read(OUTPUT / "summary.csv")
    return study, controls, summary


def partition(rows, name):
    """Quote descrittive nel disegno 3 × 3 bilanciato con un run per cella."""
    values = np.array([r[name] for r in rows]).reshape(3, 3)
    grand = values.mean()
    weights = values.mean(1, keepdims=True) - grand
    order = values.mean(0, keepdims=True) - grand
    residual = values - grand - weights - order
    sums = np.array([3 * (weights**2).sum(), 3 * (order**2).sum(), (residual**2).sum()])
    np.testing.assert_allclose(sums.sum(), ((values - grand)**2).sum())
    return dict(metric=name, mean=grand, init_pct=100*sums[0]/sums.sum(),
                order_pct=100*sums[1]/sums.sum(), residual_pct=100*sums[2]/sums.sum())


def inspect_steps(folder, epochs, *, check_converse=True):
    # Un asse per epoca e uno per batch. L'ultimo batch pesa sei grafi.
    steps = np.genfromtxt(folder / "steps.csv", delimiter=",", names=True).reshape(len(epochs), 16)
    assert all(np.isfinite(steps[key]).all() for key in steps.dtype.names)
    assert np.all(steps["epoch"] == np.arange(1, len(epochs)+1)[:, None])
    assert np.all(steps["batch"] == np.arange(1, 17))
    assert np.all(steps["n"] == [32]*15 + [6])
    no_signal = steps["silent"] == steps["n"]
    zero_body = steps["grad_body"] == 0
    assert np.all(zero_body[no_signal])
    # Il viceversa è un riscontro nei nove +FA, non una proprietà della ReLU.
    # Per la base si possono annullare anche i gradienti rispetto ai logit.
    if check_converse:
        np.testing.assert_array_equal(no_signal, zero_body)
    assert np.all(steps["grad_weight"][no_signal] == 0)
    expected = dict(train_loss=(steps["loss"] * steps["n"]).sum(1) / 486,
                    max_grad=steps["grad"].max(1), median_grad=np.median(steps["grad"], axis=1),
                    silent_pct=100 * steps["silent"].sum(1) / 486, zero_body=zero_body.sum(1))
    for key, arr in expected.items():
        np.testing.assert_allclose(arr, [float(e[key]) for e in epochs], rtol=1e-12, atol=1e-12)
    return steps


@torch.no_grad()
def frozen(model, train):
    """Valuta tutti i grafi con uno stato fisso, senza mescolare pesi di passi diversi."""
    silent = []

    def observe(layer, inputs):
        silent.append(int((inputs[0] == 0).all(1).sum()))

    with model.fc2.register_forward_pre_hook(observe):
        _, acc = evaluate(model, loader(train, torch.arange(len(train)), 32), CPU)
    return sum(silent), 100 * acc


def checkpoints(folder, study, i, j, epochs, controls, train, val):
    model, _ = new_model(study["config"])
    out = {}
    for kind in ("best", "resume"):
        cp = load(folder / f"{kind}.pt")
        assert cp["key"] == (study["study_id"], i, j)
        if kind == "resume":
            assert cp["epoch"] == len(epochs)
            for k, value in best.items():
                if k in ("model", "optimizer"):
                    torch.testing.assert_close(cp["best"][k], value, rtol=0, atol=0)
                else:
                    assert cp["best"][k] == value
        else:
            best = cp
        assert all(int(s["step"]) == cp["epoch"] * 16 for s in cp["optimizer"]["state"].values())
        model.load_state_dict(cp["model"])
        epoch = cp["epoch"]
        order = controls["val"][epoch-1]
        scores = evaluate(model, loader(val, order, 32), CPU)
        assert scores == tuple(float(epochs[epoch-1][k]) for k in ("val_loss", "val_acc"))
        out[f"{kind}_silent"], out[f"{kind}_train_pct"] = frozen(model, train)
    return out


def first_step(study, controls, train, i, j, row):
    """Un solo aggiornamento su una copia per confrontare le direzioni oltre alle norme."""
    model, opt = new_model(study["config"])
    model.load_state_dict(controls["initial"][i])
    batch = next(iter(loader(train, controls["train"][j][0], 32)))
    initial = vector(model.parameters())
    loss = cross_entropy(model(batch), batch.y)
    loss.backward()
    grad = vector(p.grad for p in model.parameters())
    opt.step()
    delta = vector(model.parameters()) - initial
    assert (loss.item(), norm(grad), norm(delta)) == (row["loss"], row["grad"], row["delta"])
    return grad.double(), delta.double()


def angles(vectors):
    def cosine(a, b):
        return float(a @ b / (a.norm()*b.norm()))

    rows = []
    for i in SEEDS:
        for j, k in combinations(SEEDS, 2):
            grad, delta = vectors[i, j]
            g, d = vectors[i, k]
            rows.append(dict(init=i, order_a=j, order_b=k, grad_cos=cosine(grad, g),
                             delta_cos=cosine(delta, d)))
    return rows


def original(seed):
    root = Path("results/graphsage-pyg142") if seed == 11 else Path("results/graphsage-fa-replicas") / f"seed-{seed}"
    folder, = root.glob(f"ENZYMES/graphsage/fa/fold-9/seed-{seed}/*-c55-*/")
    record = json.loads((folder / "summary.json").read_text())
    assert record["stage"] == "selection" and record["artifacts"] == artifact_hashes(folder)
    return read(folder / "metrics.csv"), load(folder / "best.pt")


@torch.no_grad()
def diagonal(study, split, val, controls, seed, epochs):
    historical, old_best = original(seed)
    assert len(epochs) <= len(historical)
    for old, new in zip(historical, epochs):
        assert all(old[k] == new[k] for k in ("epoch", "train_loss", "train_acc"))
        if seed == 11:
            assert all(old[k] == new[k] for k in ("val_loss", "val_acc"))
    best = load(location(OUTPUT, seed, seed) / "best.pt")
    if seed != 13:
        torch.testing.assert_close(best["model"], old_best["model"], rtol=0, atol=0)
        return []

    # Ai due checkpoint disponibili ripetiamo la validation con entrambi gli ordini.
    model, _ = new_model(study["config"])
    _, old_orders = reference(seed, study["config"], split, len(epochs))
    rows = []
    for cp in (best, old_best):
        model.load_state_dict(cp["model"])
        model.eval()
        epoch = cp["epoch"]
        predictions = []
        for order_seed, order, source in ((13, old_orders[epoch-1][1], historical),
                                          (11, controls["val"][epoch-1], epochs)):
            batches = loader(val, order, 32)
            scores = evaluate(model, batches, CPU)
            assert scores == tuple(float(source[epoch-1][k]) for k in ("val_loss", "val_acc"))
            preds = torch.cat([model(b).argmax(1) for b in batches])
            predictions.append(preds[order.argsort()])
            hits = preds == torch.tensor([int(val[k].y.item()) for k in order])
            rows.append(dict(epoch=epoch, validation_seed=order_seed, first32=int(hits[:32].sum()),
                             last22=int(hits[32:].sum()), val_acc=scores[1], val_loss=scores[0]))
        assert torch.equal(*predictions)
    return rows


def main():
    torch.set_num_threads(1)
    split = load_splits(600)[FOLD]
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        study, controls, summary = verify(tmp, split)
        (tmp / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(tmp)
    train, val = ([graphs[k] for k in ids] for ids in split[:2])
    stats, early, ties, vectors = [], [], [], {}
    for cell in summary["rows"]:
        i, j = cell["init"], cell["order"]
        folder = location(OUTPUT, i, j)
        epochs = read(folder / "epochs.csv")
        steps = inspect_steps(folder, epochs)
        record = json.loads((folder / "run.json").read_text())
        assert record["epoch"] == len(epochs) and record["best_epoch"] == cell["best_epoch"]
        assert record["workers"] == 9 and record["environment"]["threads"] == 1
        cp = checkpoints(folder, study, i, j, epochs, controls, train, val)
        vectors[i, j] = first_step(study, controls, train, i, j, steps[0, 0])
        if i == j:
            ties.extend(diagonal(study, split, val, controls, i, epochs))
        active = steps["active"].sum(1) / 486
        for e, row in enumerate(epochs):
            early.append(dict(init=i, order=j, epoch=e+1, active=active[e],
                              max_delta=steps["delta"][e].max(), mean_delta=steps["delta"][e].mean(),
                              **{k: row[k] for k in ("train_acc", "val_acc", "silent_pct", "probe_silent_pct",
                                                     "median_grad", "max_grad", "zero_body")}))
        silent = np.array([float(r["silent_pct"]) for r in epochs])
        probed = np.array([float(r["probe_silent_pct"]) for r in epochs])
        train_pct = np.array([100 * float(r["train_acc"]) for r in epochs])
        first_half = int(np.flatnonzero(silent > 50)[0]+1)
        result = dict(**cell, **cp, first_half=first_half, first_zero=int(np.flatnonzero(silent)[0]+1),
                      peak_epoch=int(train_pct.argmax()+1), zero_batches=int((steps["grad_body"] == 0).sum()),
                      tail_silent=silent[-50:].mean(), tail_probe=probed[-50:].mean(),
                      tail_train=train_pct[-50:].mean(), max_grad_epoch=int(steps["grad"].argmax()//16+1),
                      active_20=active[19], active_29=active[28], grad1=steps["grad"][0,0],
                      delta1=steps["delta"][0,0], seconds=record["seconds"], ram=record["peak_ram_mib"])
        print(i, j, len(epochs), first_half, cp, result["zero_batches"])
        stats.append(result)
    parts = [partition(stats, name) for name in ("peak_common_pct", "val_pct")]
    OUT.mkdir(exist_ok=True)
    for name, rows in (("celle", stats), ("epoche", early), ("ordini-validation", ties),
                       ("primo-passo", angles(vectors)), ("quote", parts)):
        write(name + ".csv", rows)
    print("Epoche, batch e batch senza segnale", len(early), 16*len(early), sum(r["zero_batches"] for r in stats))
    print("Dati verificati in", OUT)


if __name__ == "__main__":
    main()
