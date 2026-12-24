"""Verifica e riepilogo del confronto GraphSAGE +FA. Solo train e validation."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from ablation import (ARMS, DEFAULT_FOLD, StudyModel, completed, make_study_loaders,
                      output_dir, read_study)
from campaign_store import check_completed, read_manifest
from dataset import load_enzymes, load_splits
from diagnose_gradients import skip_test, write_rows
from protocol import digest
from training import evaluate

METRICS = ("train_loss", "train_acc", "val_loss", "val_acc")


def verify_control(campaign, seed, rows, best, study):
    fold = study["fold"]
    manifest = read_manifest(campaign)
    for k in ("operators", "protocol", "data", "sources", "threads", "device"):
        if manifest[k] != study["campaign"][k]:
            raise ValueError(f"Campagna di riferimento incompatibile per {k}")
    parent = campaign / f"ENZYMES/graphsage/fa/fold-{fold}/seed-{seed}"
    # La selezione può aver scelto un altro candidato in questo fold.
    # In tal caso non esiste un assessment storico direttamente confrontabile.
    path, = parent.glob("*/summary.json")
    record = json.loads(path.read_text())
    candidate = study["config"]["candidate"]
    if record["candidate"] != candidate:
        raise ValueError(f"Fold {fold}: la campagna ha scelto il candidato {record['candidate']}, "
                         f"lo studio usa il {candidate}. Usa solo --verify-weights.")
    if (record["fold"] != fold or record["seed"] != seed or record["status"] != "COMPLETED"
            or record["stage"] != "assessment" or record["campaign_id"] != manifest["campaign_id"]
            or check_completed(campaign, path.parent, manifest, record) != ("graphsage", "fa", fold)):
        raise ValueError(f"Riferimento non valido in {path.parent}")
    with (path.parent / "metrics.csv").open() as file:
        ref = list(csv.DictReader(file))
    limit = study["epochs"]
    if len(rows) != min(len(ref), limit):
        raise ValueError(f"Durata del controllo diversa per seed {seed}")
    for row, expected in zip(rows, ref):
        if any(float(row[k]) != float(expected[k]) for k in METRICS):
            raise ValueError(f"Controllo divergente, seed {seed}, epoca {row['epoch']}")
    if len(rows) == len(ref):
        historical = torch.load(path.parent / "best.pt", map_location="cpu", weights_only=True)
        if historical["epoch"] != best["epoch"]:
            raise ValueError("È cambiata la scelta su validation.")
        for key in ("model", "optimizer"):
            torch.testing.assert_close(best[key], historical[key], rtol=0, atol=0)


def verify_pairing(orders, seed, record, rows):
    # Le durate possono differire per early stopping. Si confrontano tutte le
    # epoche sovrapposte, anche oltre l'arresto del controllo originale.
    for i, row in enumerate(rows, 1):
        pair = record["initialization"], row["train_order"], row["val_order"]
        if orders.setdefault((seed, i), pair) != pair:
            raise ValueError(f"Accoppiamento errato, seed {seed}, epoca {i}")


def check_steps(path, rows, arm, limit):
    # Qui tutte le colonne sono numeriche. Ogni epoca comprende 15 batch
    # completi e uno da 6, quindi 486 esempi ma 16 aggiornamenti di Adam.
    with path.open() as file:
        fields = file.readline().strip().split(",")
        values = np.loadtxt(file, delimiter=",")
    if values.shape != (16 * len(rows), len(fields)) or not np.isfinite(values).all():
        raise ValueError(f"Misure non finite o incomplete in {path}")
    x = dict(zip(fields, values.T))
    if (not np.array_equal(x["epoch"], np.repeat(np.arange(1, len(rows)+1), 16))
            or not np.array_equal(x["batch"], np.tile(np.arange(1, 17), len(rows)))
            or not np.array_equal(x["n"], np.tile([32]*15 + [6], len(rows)))):
        raise ValueError(f"Ordine o dimensione batch errati in {path}")
    for name in ("silent", "nonpositive"):
        pct = 100 * x[name].reshape(-1, 16).sum(1) / 486
        np.testing.assert_array_equal(pct, [float(r[name+"_pct"]) for r in rows])
    if arm != "leaky":
        np.testing.assert_array_equal(x["nonpositive"], x["silent"])
    if arm == "clip":
        # clip_grad_norm_ usa una piccola costante nel denominatore e lavora
        # in float32. Le norme nel CSV sono invece accumulate in float64.
        raw = x["grad"]
        expected = raw * np.minimum(1, limit / (raw + 1e-6))
        np.testing.assert_allclose(x["grad_applied"], expected, rtol=1e-5, atol=1e-9)
    else:
        np.testing.assert_array_equal(x["grad"], x["grad_applied"])
    return x


def verify_weights(study, data, best, choice):
    """Ripete il forward di validation con i pesi salvati e lo stesso ordine."""
    graphs, split = data
    device = torch.device(study["device"])
    size = study["config"]["batch_size"]
    torch.manual_seed(best["seed"])
    model = StudyModel(best["arm"], study["config"]["params"]).to(device)
    model.load_state_dict(best["model"])
    _, val = make_study_loaders(graphs, split, size)
    # GraphSAGE e Adam non consumano numeri casuali dopo l'inizializzazione.
    # Per saltare un'epoca bastano i tre shuffle, nell'ordine train, test, val.
    for _ in range(best["epoch"] - 1):
        for size_split in (len(split[0]), len(split[2]), len(split[1])):
            skip_test(size_split, size)
    skip_test(len(split[0]), size)
    skip_test(len(split[2]), size)
    loss, acc = evaluate(model, val, device)
    if (val.sampler.order_hash != choice["val_order"]
            or (loss, acc) != (best["val_loss"], best["val_acc"])):
        raise ValueError(f"Validation divergente per {best['arm']} seed {best['seed']}. "
                         "Controlla device, CPU e variabili di ambiente.")


def summarize_run(root, study, arm, seed, orders, campaign, data):
    folder = root / arm / f"seed-{seed}"
    if not completed(folder, study, arm, seed):
        raise ValueError(f"Run non concluso in {folder}. Controlla --status.")
    record = json.loads((folder / "run.json").read_text())
    with (folder / "epochs.csv").open() as file:
        rows = list(csv.DictReader(file))
    verify_pairing(orders, seed, record, rows)
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    choice = max(rows, key=lambda x: (float(x["val_acc"]), int(x["epoch"])))
    if (len(rows) != record["epoch"] or best["epoch"] != int(choice["epoch"])
            or best["epoch"] != record["best_epoch"] or best["arm"] != arm
            or best["seed"] != seed or best["study_id"] != study["study_id"]
            or any(best[k] != float(choice[k]) for k in METRICS)
            or len(rows) != min(study["epochs"], best["epoch"] + study["patience"])):
        raise ValueError(f"Checkpoint o arresto incoerente in {folder}")
    if data is not None:
        verify_weights(study, data, best, choice)
    if campaign is not None and arm == "original":
        verify_control(campaign, seed, rows, best, study)
    x = check_steps(folder / "steps.csv", rows, arm, study["clip"])
    train = np.array([100 * float(r["train_acc"]) for r in rows])
    tail = slice(-50*16, None)
    summary = dict(fold=study["fold"], arm=arm, seed=seed, epochs=len(rows), best_epoch=best["epoch"],
                   first_half_silent=next((int(r["epoch"]) for r in rows if float(r["silent_pct"]) > 50), None),
                   val_pct=100 * best["val_acc"], train_at_best_pct=100 * best["train_acc"],
                   peak_train_pct=train.max(), last_train_pct=train[-1], tail_train_pct=train[-50:].mean(),
                   tail_silent_pct=mean(float(r["silent_pct"]) for r in rows[-50:]),
                   tail_nonpositive_pct=mean(float(r["nonpositive_pct"]) for r in rows[-50:]),
                   tail_zero_body_pct=100 * (x["grad_body"][tail] == 0).mean(),
                   tail_median_grad=np.median(x["grad"][tail]),
                   tail_median_relative_pct=100 * np.median(x["relative"][tail]),
                   peak_grad=x["grad"].max(), peak_applied=x["grad_applied"].max(),
                   clipped_pct=100 * (x["grad"] > study["clip"]).mean() if arm == "clip" else 0.,
                   seconds=record["seconds"], peak_ram_mib=record["peak_ram_mib"])
    return summary, rows


def matched_window(curves, reports):
    # Finestra comune anche fra seed. Le ultime 50 epoche proprie di ciascun
    # run descrivono l'esito finale ma possono riferirsi a tempi molto diversi.
    end = min(map(len, curves.values()))
    for item in reports:
        arm, seed = item["arm"], item["seed"]
        window = curves[arm, seed][max(0, end-50):end]
        item["common_end"] = end
        item["common_train_pct"] = 100 * mean(float(r["train_acc"]) for r in window)
        item["common_silent_pct"] = mean(float(r["silent_pct"]) for r in window)
        original = next(r for r in reports if r["arm"] == "original" and r["seed"] == seed)
        item["paired_val_pp"] = item["val_pct"] - original["val_pct"]


def draw(curves, seeds, path, fold):
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    labels = {"original": "Originale", "mean": "Media FA", "clip": "Clipping 1", "leaky": "LeakyReLU"}
    colors = {"original": "#495366", "mean": "#007d70", "clip": "#c74824", "leaky": "#703eae"}
    for j, seed in enumerate(seeds):
        for arm in ARMS:
            rows = curves[arm, seed]
            epochs = np.arange(1, len(rows)+1)
            for i, key in enumerate(("train_acc", "silent_pct")):
                y = np.array([float(r[key]) for r in rows]) * (100 if i == 0 else 1)
                # Finestra solo retrospettiva. I CSV conservano il dato grezzo.
                total = np.r_[0., y.cumsum()]
                smooth = (total[epochs] - total[(epochs-10).clip(min=0)]) / epochs.clip(max=10)
                ax = grid[i, j]
                ax.plot(epochs, smooth, color=colors[arm], label=labels[arm], lw=1.6,
                        ls="--" if arm == "leaky" else "-")
                ax.plot(epochs[-1], smooth[-1], "o", ms=4, color=colors[arm])
        grid[0, j].set_title(f"Seed {seed}", loc="left", weight="bold", color="#27334b")
        grid[1, j].set_xlabel("Epoca")
    for ax in grid.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.22)
        ax.margins(x=.025)
    grid[0, 0].set_ylabel("Accuracy di training (%)")
    grid[1, 0].set_ylabel("Grafi con vettore nullo (%)")
    fig.text(.073, .93, "GraphSAGE +FA  /  ENZYMES", weight="bold", fontsize=17, color="#27334b")
    fig.text(.073, .885, f"Fold {fold}    •    Candidato 55    •    Media mobile delle ultime 10 epoche    •    Il punto indica la fine del run")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper right", ncol=4, frameon=False,
               bbox_to_anchor=(.975, .975))
    fig.subplots_adjust(left=.075, right=.97, top=.79, bottom=.10, hspace=.20, wspace=.10)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def report(root, campaign=None, plot=False, verify=False):
    study = read_study(root)
    data = None
    if verify:
        torch.set_num_threads(study["threads"])
        for name, sha in study["campaign"]["data"].items():
            if digest(Path("data") / name) != sha:
                raise ValueError(f"Dati cambiati: {name}")
        graphs = load_enzymes(force_reload=True)
        data = graphs, load_splits(len(graphs))[study["fold"]]
    curves, orders, reports = {}, {}, []
    for arm in ARMS:
        for seed in study["seeds"]:
            item, rows = summarize_run(root, study, arm, seed, orders, campaign, data)
            reports.append(item)
            curves[arm, seed] = rows
    matched_window(curves, reports)
    with (root / "comparison.csv").open("w") as file:
        write_rows(file, reports)
    print(f"Fold {study['fold']} | candidato {study['config']['candidate']}")
    print("Condizione   Seed   Epoca   Val %   Δ pp   Train finale* %   Grafi nulli* %")
    for r in reports:
        print(f"{r['arm']:12} {r['seed']:4} {r['best_epoch']:7} {r['val_pct']:7.2f}"
              f" {r['paired_val_pp']:+6.2f} {r['tail_train_pct']:17.2f} {r['tail_silent_pct']:15.2f}")
    print("* Media delle ultime 50 epoche disponibili. Δ rispetto al controllo dello stesso seed.")
    if campaign is not None:
        print("Controlli originali verificati rispetto alla campagna.")
    if verify:
        print("Verificate le metriche di validation sui 12 checkpoint ricaricati.")
    if plot:
        draw(curves, study["seeds"], root / "comparison.png", study["fold"])
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(10))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-original", type=Path, help="Directory della campagna pyg142")
    parser.add_argument("--verify-weights", action="store_true", help="Ripeti la validation dei best.pt")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    root = args.output_dir or output_dir(DEFAULT_FOLD if args.fold is None else args.fold)
    if args.fold is not None and read_study(root)["fold"] != args.fold:
        parser.error("Fold diverso da quello registrato.")
    report(root, args.verify_original, args.plot, args.verify_weights)
