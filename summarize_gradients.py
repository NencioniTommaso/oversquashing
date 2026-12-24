"""Riassume le tre repliche verificate. Il grafico richiede Matplotlib."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from dataset import load_enzymes, load_splits
from diagnose_gradients import CPU, Trace, probe, reference, write_rows
from protocol import digest
from train import build_model


def final_probe(model, batch):
    """Tetto di accuracy a rappresentazioni fisse e gradienti del solo gruppo a zero."""
    trace = Trace(model)
    hidden = []
    handle = model.fc2.register_forward_pre_hook(lambda module, args: hidden.append(args[0].detach()))
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(batch)
        silent = (hidden[0] == 0).all(dim=1)
        n = len(silent)
        counts = torch.bincount(batch.y[silent], minlength=logits.size(1))
        # Anche classificando bene tutti gli altri grafi, fra i vettori nulli
        # una testa deterministica può indovinare al più la classe più comune.
        report = dict(silent=int(silent.sum()), counts=counts.tolist(),
                      ceiling_pct=100 * (n - int(silent.sum()) + int(counts.max())) / n,
                      accuracy_pct=100 * int((logits.argmax(1) == batch.y).sum()) / n)
        if silent.any():
            torch.testing.assert_close(logits[silent], model.fc2.bias.expand_as(logits[silent]),
                                       rtol=0, atol=0)
            F.cross_entropy(logits[silent], batch.y[silent]).backward()
            g = trace.gradients()
            report.update(silent_body=g["grad_body"], silent_weight=g["grad_weight"],
                          silent_bias=g["grad_bias"])
        return report
    finally:
        handle.remove()
        trace.close()
        model.zero_grad(set_to_none=True)


def summarize(steps, metrics):
    if len(steps) != len(metrics) * 16:
        raise ValueError("Numero di batch inatteso.")
    for i, ref in enumerate(metrics, 1):
        block = steps[(i-1)*16:i*16]
        if (not np.all(block["epoch"] == i) or not np.array_equal(block["batch"], np.arange(1, 17))
                or block["n"].sum() != 486):
            raise ValueError(f"Batch incoerenti per epoca {i}")
        yield dict(epoch=i, train_pct=100 * float(ref["train_acc"]), loss=float(ref["train_loss"]),
                   off_pct=100 * block["silent"].sum() / 486,
                   active_per_graph=block["active"].sum() / 486,
                   zero_body=int((block["grad_body"] == 0).sum()),
                   peak_grad=block["grad"].max(), median_grad=np.median(block["grad"]),
                   median_conv1=np.median(block["grad_conv1"]),
                   median_delta_pct=100 * np.median(block["relative"]))


def draw(curves, path):
    import matplotlib.pyplot as plt
    colors = {21: "#ab391c", 23: "#8445b2", 22: "#007672"}
    fig, grid = plt.subplots(3, 2, figsize=(11, 8), sharex="col", sharey="row",
                             gridspec_kw={"width_ratios": [1.1, 1]})
    for j, (lo, hi) in enumerate([(1, 60), (800, 845)]):
        for seed, rows in curves.items():
            if len(rows) < hi:
                continue
            for ax, key in zip(grid[:, j], ("train_pct", "off_pct", "median_grad")):
                ax.plot(range(lo, hi + 1), [r[key] for r in rows[lo-1:hi]],
                        color=colors[seed], lw=1.8, label=f"Seed {seed}")
        for ax in grid[:, j]:
            ax.set_xlim(lo, hi)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.28)
            if j:
                ax.axvline(821, color="#565e70", ls="--", lw=1)
        grid[2, j].set_xlabel("Epoca")
    for ax in grid[:2, 0]:
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
    grid[2, 0].set_yscale("log")
    grid[0, 0].set_ylabel("Accuracy di training (%)")
    grid[1, 0].set_ylabel("Grafi con ReLU tutta a zero (%)")
    grid[2, 0].set_ylabel("Mediana della norma L2\ndel gradiente (scala log)")
    grid[0, 0].set_title("Prime 60 epoche", loc="left")
    grid[0, 1].set_title("Crollo del seed 22  ·  epoca 821", loc="left")
    fig.text(.09, .95, "GraphSAGE +FA  /  ENZYMES", weight="bold", fontsize=17)
    fig.text(.09, .912, "Operatori pyg142    •    Fold 3    •    Candidato 55    •    Adam, lr 0,001")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .983), ncol=3, frameon=False)
    fig.subplots_adjust(left=.10, right=.97, top=.84, hspace=.21, bottom=.08, wspace=.10)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def report(root, output, plot):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy("data/ENZYMES.zip", tmp)
        graphs = load_enzymes(Path(tmp))
    train_ids, _, _ = load_splits(len(graphs))[3]
    batch = Batch.from_data_list([graphs[i] for i in train_ids])
    curves = {}
    for seed in (21, 23, 22):
        folder = output / f"seed-{seed}"
        cfg, hashes, metrics, best = reference(root, seed)
        info = json.loads((folder / "diagnostic.json").read_text())
        if (info["status"] != "COMPLETED" or info["identity"]["source"] != hashes or
                any(digest(folder / f) != sha for f, sha in info["files"].items())):
            raise ValueError(f"Diagnosi incompleta o alterata per seed {seed}")
        steps = np.genfromtxt(folder / "steps.csv", delimiter=",", names=True)
        curves[seed] = list(summarize(steps, metrics))
        with (folder / "epochs.csv").open("w") as file:
            write_rows(file, curves[seed])
        model, _, _ = build_model("graphsage", "fa", cfg["models"]["graphsage"], CPU,
                                   operators="pyg142")
        # Verifica di nuovo la sonda sul checkpoint, anche per rilevare
        # un eventuale cambio di kernel numerico tra replica e riepilogo.
        model.load_state_dict(best["model"])
        with (folder / "probe.csv").open() as file:
            expected = list(csv.DictReader(file))
        actual = [{k: str(v) for k, v in row.items()} for row in probe(model, batch)]
        if actual != expected:
            raise ValueError("Sonda divergente. Controlla CPU e variabili di ambiente.")
        state = torch.load(folder / "resume.pt", map_location=CPU, weights_only=True)
        if state["epoch"] != len(metrics):
            raise ValueError("Stato finale incompleto.")
        model.load_state_dict(state["model"])
        final = final_probe(model, batch)
        with (folder / "final_probe.csv").open("w") as file:
            write_rows(file, [final])
        tail = steps[-50*16:]
        print(f"Seed {seed} | ultime 50 epoche | grafi a zero {100*tail['silent'].sum()/(50*486):.2f}%"
              f" | batch con gradiente nullo fino a fc1 {(tail['grad_body']==0).sum()}/800")
        print(f"Pesi finali | accuracy {final['accuracy_pct']:.2f}% | tetto {final['ceiling_pct']:.2f}%")
    if plot:
        draw(curves, output / "gradients.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("results/graphsage-pyg142"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/gradients"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report(args.campaign, args.output_dir, args.plot)
