"""Controlli sul confronto di Adam, fold 9. Gli archivi sono letti senza modificarli."""

import csv
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import cross_entropy

import adam_study as adam
from dataset import load_enzymes, load_splits
from diagnose_gradients import norm, vector
from report.verifica_incrocio import frozen, inspect_steps, load, read, verify_study_inputs
from seed_study import CPU, FOLD, loader, location, read_study
from training import evaluate

ROOT = adam.OUTPUT
OUT = Path("results/analisi-adam/confronto")


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs(split):
    study = read_study(ROOT)
    summary = adam.summarize(ROOT, study, verify_only=True)
    expected, controls = adam.prepare(CPU, 1000, split)
    # L'archivio precedente permette di verificare le impronte anche alla fonte.
    assert expected["reference"] is not None
    verify_study_inputs(study, expected)
    for path in (ROOT, adam.seeds.OUTPUT):
        torch.testing.assert_close(load(path / "controls.pt"), controls, atol=0, rtol=0)
    assert all(r["replay_matches"] for r in summary["pairs"] if r["variant"] == "fa")
    return study, controls, summary


def first_steps(model, opt, train, order, logged):
    """Ripete due aggiornamenti su una copia. Ogni ramo calcola il proprio gradiente."""
    result = []
    batches = iter(loader(train, order, 32))
    for k in range(2):
        batch = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = cross_entropy(model(batch), batch.y)
        loss.backward()
        assert loss.item() == logged[k]["loss"]
        opt.step()
        result.append(vector(model.parameters()))
    return result


def inspect_run(study, controls, train, val, cell, pair, state):
    v, i, j, method = (cell[k] for k in ("variant", "init", "order", "method"))
    folder = location(ROOT / v, i, j) / method
    epochs = read(folder / "epochs.csv")
    steps = inspect_steps(folder, epochs, check_converse=v == "fa")
    model, opt = adam.make_model(v, method, study["config"]["params"], controls["initial"][i], CPU)
    initial_steps = first_steps(model, opt, train, controls["train"][j][0], steps[0])
    best = load(folder / "best.pt")
    for k, value in best.items():
        if k in ("model", "optimizer"):
            torch.testing.assert_close(state["best"][k], value, atol=0, rtol=0)
        else:
            assert state["best"][k] == value
    assert pair["runs"][method] == dict(epoch=len(epochs), done=True, best_epoch=best["epoch"],
                                         best_val_acc=best["val_acc"])
    assert state["epoch"] == len(epochs)
    info = {}
    for kind, cp in (("best", best), ("last", state)):
        epoch = cp["epoch"]
        moments = cp["optimizer"]["state"]
        assert len(moments) == len(list(model.parameters()))
        assert all(int(x["step"]) == epoch * 16 for x in moments.values())
        model.load_state_dict(cp["model"])
        scores = evaluate(model, loader(val, controls["val"][epoch-1], 32), CPU)
        assert scores == tuple(float(epochs[epoch-1][k]) for k in ("val_loss", "val_acc"))
        info[f"{kind}_silent"], info[f"{kind}_train_pct"] = frozen(model, train)
    # Le percentuali float32 possono distinguere due checkpoint con pari conteggi.
    # Conserviamo il checkpoint effettivo e contiamo le vittorie su 54 grafi.
    hits = [round(float(r["val_acc"]) * len(val)) for r in epochs]
    assert max(hits) == hits[best["epoch"]-1]
    h = cell["horizon"]
    silent = steps["silent"].sum(axis=1)
    first_half = next((e for e, n in enumerate(silent, 1) if n > len(train)/2), None)
    stats = dict(**cell, **info, val_hits=max(hits), val_hits_common=max(hits[:h]),
                 first_half_silent=first_half, zero_batches=int((steps["grad_body"] == 0).sum()),
                 all_silent_batches=int((steps["silent"] == steps["n"]).sum()),
                 train_451_500=100*mean(float(r["train_acc"]) for r in epochs[h-50:h]),
                 tail_silent_pct=100*float(silent[-50:].mean()) / len(train))
    return stats, initial_steps


def paired_rows(rows, pairs):
    by_key = {(r["variant"], r["init"], r["order"], r["method"]): r for r in rows}
    for p in pairs:
        key = (p["variant"], p["init"], p["order"])
        new, old = (by_key[(*key, m)] for m in adam.METHODS)
        rest = [r for r in pairs if r["variant"] == key[0] and r is not p]
        yield dict(**p, delta_val_hits=old["val_hits"]-new["val_hits"],
                   delta_val_hits_common=old["val_hits_common"]-new["val_hits_common"],
                   minus_one_peak_pp=mean(r["delta_peak_pp"] for r in rest),
                   minus_one_val_pp=mean(r["delta_val_pp"] for r in rest))


def verify_zero_gradients(study, controls, train):
    """Caso base 12/12. Ripercorre il training fino all'ultima eccezione osservata."""
    path = location(ROOT / "base", 12, 12) / "historical"
    logs = read(path / "steps.csv")
    targets = {t for t, r in enumerate(logs) if float(r["grad_body"]) == 0 and r["silent"] != r["n"]}
    model, opt = adam.make_model("base", "historical", study["config"]["params"], controls["initial"][12], CPU)
    model.train()
    rows = []
    last = max(targets)
    for e in range(last // 16 + 1):
        for k, batch in enumerate(loader(train, controls["train"][12][e], 32)):
            t = 16*e + k
            opt.zero_grad(set_to_none=True)
            features = []
            if t in targets:
                # Una riga di h e di logits per grafo. Conserviamo il gradiente
                # di logits solo nei batch in cui il log mostra l'eccezione.
                with model.fc2.register_forward_pre_hook(lambda layer, x: features.append(x[0].detach())):
                    logits = model(batch)
                logits.retain_grad()
            else:
                logits = model(batch)
            loss = cross_entropy(logits, batch.y)
            loss.backward()
            assert loss.item() == float(logs[t]["loss"])
            if t in targets:
                active = features[0].ne(0).any(1)
                assert active.sum() == 1
                assert logits.grad[~active].any()
                assert model.fc2.bias.grad.any()
                assert norm(model.fc2.weight.grad.flatten()) == float(logs[t]["grad_weight"])
                assert not any(p.grad.any() for layer in [*model.convs, model.fc1] for p in layer.parameters())
                # Rivalutiamo solo la derivata della loss sugli stessi logit
                # in float64. Questo calcolo non modifica i pesi né il training.
                z = logits.detach().double().requires_grad_()
                grad64, = torch.autograd.grad(cross_entropy(z, batch.y), z)
                assert grad64[active].abs().max() > 0
                scores = z.detach()[active][0]
                assert scores.argmax() == batch.y[active][0]
                margin = float(scores.topk(2).values.diff().neg().item())
                rows.append(dict(epoch=e+1, batch=k+1, size=len(z), margin=margin,
                                 max_abs_grad32=logits.grad[active].abs().max().item(),
                                 max_abs_grad64=grad64[active].abs().max().item(),
                                 max_abs_weight=model.fc2.weight.grad.abs().max().item()))
            opt.step()
            if t == last:
                return rows


def main():
    torch.set_num_threads(1)
    split = load_splits(600)[FOLD]
    study, controls, summary = verify_inputs(split)
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    train, val = ([graphs[k] for k in ids] for ids in split[:2])
    rows, pairs = [], []
    for p in summary["pairs"]:
        v, i, j = key = (p["variant"], p["init"], p["order"])
        folder = location(ROOT / v, i, j)
        record = json.loads((folder / "run.json").read_text())
        assert record["workers"] == 18 and record["environment"]["threads"] == 1
        state = load(folder / "resume.pt")
        assert state["key"] == (study["study_id"], *key)
        initial = {}
        for cell in summary["rows"]:
            if (cell["variant"], cell["init"], cell["order"]) != key:
                continue
            method = cell["method"]
            row, initial[method] = inspect_run(study, controls, train, val, cell, record, state[method])
            rows.append(row)
        distances = read(folder / "distance.csv")
        assert p["common_steps"] == len(distances)
        for actual, expected in zip(adam.distances(1, **initial), distances[:2], strict=True):
            for k, value in actual.items():
                assert value == float(expected[k])
        ds = np.array([float(d["relative"]) for d in distances])
        assert np.isfinite(ds).all() and (ds >= 0).all()
        pairs.append(dict(**p, seconds=record["seconds"], peak_ram_mib=record["peak_ram_mib"],
                          **{f"d{step}": ds[step-1] for step in (2, 16, 160, 480, 1600, 8000)}))
        print(v, i, j, "verificati", flush=True)
    paired = list(paired_rows(rows, pairs))
    OUT.mkdir(exist_ok=True, parents=True)
    exceptions = verify_zero_gradients(study, controls, train)
    assert len(exceptions) == sum(r["zero_batches"]-r["all_silent_batches"] for r in rows)
    print("Derivata nulla dei logit del grafo attivo in float32",
          sum(r["max_abs_grad32"] == 0 for r in exceptions), "su", len(exceptions))
    write("training.csv", rows)
    write("coppie.csv", paired)
    write("saturazione.csv", exceptions)
    epochs = sum(r["epochs"] for r in rows)
    print(len(rows), "training,", epochs, "epoche,", 16*epochs, "batch,",
          sum(r["common_steps"] for r in pairs), "passi appaiati")
    for v in adam.VARIANTS:
        group = [r for r in paired if r["variant"] == v]
        print(v, "distanze mediane", [median(r[f"d{k}"] for r in group) for k in (2, 16, 160, 8000)])
        print("Differenze in validation su 54 grafi", [r["delta_val_hits"] for r in group])


if __name__ == "__main__":
    main()
