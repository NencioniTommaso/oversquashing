"""Rigenera tabelle e figure della relazione a partire dai log locali già conclusi."""
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
TAB = HERE / "tabelle"
FIG = HERE / "figure"
SEEDS = (21, 22, 23)
FOLDS = (3, 7, 9)
NAMES = dict(original="Originale", mean="Media FA", clip="Clipping", leaky="LeakyReLU")
INK, TEAL, RED, BLUE = "#172F46", "#007769", "#B74425", "#554BA4"
COLORS = dict(original=INK, mean=TEAL, clip=RED, leaky=BLUE)
mpl.rcParams.update({"font.size": 8, "font.family": "DejaVu Serif", "axes.titleweight": "bold",
                     "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "0.68", "axes.linewidth": .7,
                     "pdf.fonttype": 42})


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def num(value):
    return f"{float(value):.2f}".replace(".", ",")


def row(*values):
    return " & ".join(map(str, values)) + r" \\"


def save(name, lines):
    (TAB / f"{name}.tex").write_text("% Generato da estrai.py\n" + "\n".join(lines) + "\n")


def finish(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.025,
                metadata={"CreationDate": None, "Creator": "report/estrai.py"})
    plt.close(fig)


def style(ax):
    ax.tick_params(length=0, pad=3)
    ax.grid(axis="y", color="0.88", linewidth=.6)
    ax.set_axisbelow(True)


def campaign(folder, variant):
    root = RES / folder
    runs = [r for r in read(root / "experiments.csv")
            if r["variant"] == variant and r["status"] == "COMPLETED"]
    assert len(runs) == 750, f"{root} / {variant}: campagna incompleta o duplicata"
    data = []
    for fold in range(10):
        group = [r for r in runs if int(r["fold"]) == fold]
        sel = [r for r in group if r["stage"] == "selection"]
        assert len(sel) == 72 and {int(r["candidate"]) for r in sel} == set(range(1, 73))
        assert all(int(r["seed"]) == 11 for r in sel)
        best = max(sel, key=lambda r: (float(r["val_acc"]), int(r["candidate"])))
        final = sorted((r for r in group if r["stage"] == "assessment"), key=lambda r: r["seed"])
        assert [int(r["seed"]) for r in final] == list(SEEDS)
        assert all(r["candidate"] == best["candidate"] for r in final)
        tests = [100 * float(r["test_acc"]) for r in final]
        for r in final:
            r["peak"] = max(100 * float(x["train_acc"]) for x in read(root/r["run_dir"]/"metrics.csv"))
        data.append(dict(fold=fold, cid=int(best["candidate"]), sel=100*float(best["val_acc"]),
                         val=mean(100*float(r["val_acc"]) for r in final), runs=final,
                         test=mean(tests), tests=tests))
    scores = [r["test"] for r in data]
    ref = json.loads((root / f"table2-graphsage-{variant}.json").read_text())["series"][0]
    np.testing.assert_allclose([mean(scores), pstdev(scores)],
                               [ref["test_mean_pct"], ref["test_std_pct"]], atol=1e-8, rtol=0)
    print(folder, variant, num(mean(scores)), num(pstdev(scores)))
    return data


def comparison(base, modern, historical):
    folds, seeds = [], []
    for b, m, h in zip(base, modern, historical, strict=True):
        folds.append(row(h["fold"], b["cid"], num(b["test"]), m["cid"], num(m["test"]),
                         h["cid"], *(num(x) for x in h["tests"]), num(h["test"])))
        if h["cid"] == 55:
            for r in h["runs"]:
                seeds.append(row(h["fold"], r["seed"], r["best_epoch"], r["epochs_run"],
                                 num(r["peak"]), *(num(100*float(r[k])) for k in
                                                   ("train_acc", "val_acc", "test_acc"))))
    save("fold", folds)
    save("candidato", seeds)
    weak = [v for h in historical for v in h["runs"] if v["peak"] < 40]
    assert {(int(v["fold"]), int(v["seed"])) for v in weak} == {(3,21),(3,23),(7,21),(7,23)}
    groups = [[h["test"] for h in historical if (h["cid"] == 55) == flag] for flag in (True, False)]
    p = len(groups[0]) / len(historical)
    between = p * (1 - p) * (mean(groups[0]) - mean(groups[1]))**2
    share = between / pstdev(h["test"] for h in historical)**2
    print("Quota di varianza tra gruppi", share)
    for flag in (True, False):
        group = [v for h in historical for v in h["runs"] if (v["peak"] < 40) == flag]
        print(len(group), "run, test", num(mean(100*float(v["test_acc"]) for v in group)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.65), sharey=True)
    for h in historical:
        i = h["fold"]
        color = RED if h["cid"] == 55 else TEAL
        if h["cid"] == 55:
            for ax in (a, b):
                ax.axvspan(i-.44, i+.44, color="#FDF0EB", zorder=-1)
        a.plot([i,i], [h["sel"],h["val"]], lw=1.6, color=color)
        a.scatter(i,h["sel"],s=23,color="white",edgecolor=color,lw=1.1,zorder=3)
        a.scatter(i,h["val"],s=17,color=color,zorder=4)
        for j, marker in enumerate(("o","^","s")):
            b.scatter(i+(j-1)*.21,h["tests"][j],s=13,color=color,marker=marker,lw=0)
        b.plot([i-.32,i+.32],[h["test"]]*2,lw=1.55,color=INK,zorder=5)
    for ax in (a,b):
        style(ax)
        ax.set(xticks=range(10), xlim=(-.6,9.6), ylim=(17,89), xlabel="Fold")
        for i in (3,7):
            ax.get_xticklabels()[i].set_weight("bold")
    a.set_ylabel("Accuracy (%)")
    a.set_title("A    Validation", loc="left")
    b.set_title("B    Test", loc="left")
    a.legend(handles=[Line2D([],[],lw=0,marker="o",ms=5,color=INK,markerfacecolor=v,label=k)
                      for v,k in [("white","Selezione"),(INK,"Riaddestramenti")]],
             loc="upper center", bbox_to_anchor=(.5,-.24), frameon=False, ncol=2, fontsize=7,
             handlelength=1, columnspacing=1.3, handletextpad=.4)
    b.legend(handles=[Line2D([],[],lw=0,ms=4,color=TEAL,marker=m,label=str(s))
                      for m,s in zip(("o","^","s"),SEEDS)] + [Line2D([],[],color=INK,label="Media")],
             loc="upper center", bbox_to_anchor=(.5,-.24), frameon=False, ncol=4, fontsize=7,
             handlelength=1.1, columnspacing=.9, handletextpad=.3)
    fig.subplots_adjust(left=.085,right=.995,bottom=.26,top=.89,wspace=.10)
    finish(fig, "selezione")


def gradients():
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 4.25), sharex="col", sharey="row")
    probes, limits = [], []
    for seed, color, ls in zip(SEEDS, (RED, TEAL, BLUE), ("-", "--", "-.")):
        path = RES / "gradients" / f"seed-{seed}"
        runs = read(path / "epochs.csv")
        assert len(runs) == json.loads((path / "diagnostic.json").read_text())["verified_epochs"]
        for col, (lo, hi) in enumerate(((1,60), (810,835))):
            if hi > len(runs):
                continue
            for ax, key in zip(axes[:,col], ("train_pct", "off_pct", "median_grad")):
                ax.plot(range(lo,hi+1), [float(r[key]) for r in runs[lo-1:hi]],
                        color=color, lw=1.25, ls=ls, label=f"Seed {seed}")
        add, avg = read(path / "probe.csv")
        assert (add["reduction"], avg["reduction"]) == ("add", "mean")
        probes.append(row(seed, *(num(r[k]) for k in ("rms3","grad","loss") for r in (add,avg))))
        p, = read(path / "final_probe.csv")
        assert float(p["silent_body"]) == float(p["silent_weight"]) == 0
        limits.append(row(seed, len(runs), p["silent"], num(p["accuracy_pct"]), num(p["ceiling_pct"])))
    save("sonde",probes)
    save("limiti",limits)
    for c, bounds in enumerate(((1,60),(810,835))):
        for ax in axes[:2,c]:
            ax.set(ylim=(-4,104), yticks=(0,50,100))
        axes[2,c].set(yscale="log", ylim=(.08, 14000), yticks=(.1,10,1000), xlabel="Epoca")
        axes[2,c].yaxis.set_minor_locator(NullLocator())
        for ax in axes[:,c]:
            style(ax)
            ax.set(xlim=bounds)
            if c:
                ax.axvline(821,lw=.8,ls=":",color=INK)
    axes[0,0].set_ylabel("Train (%)")
    axes[1,0].set_ylabel("Vettori nulli (%)")
    axes[2,0].set_ylabel("Norma di g")
    axes[0,0].set_title("A    Prime 60 epoche",loc="left")
    axes[0,1].set_title("B    Crollo del seed 22",loc="left")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.105,right=.98,bottom=.19,top=.925,hspace=.29,wspace=.13)
    finish(fig, "gradienti")


def interventions():
    data = {}
    fig, grid = plt.subplots(3, 3, figsize=(6.3, 4.65), sharex=True, sharey=True)
    lines = []
    for i, fold in enumerate(FOLDS):
        folder = RES / ("ablation" if fold == 3 else f"ablation-fold-{fold}")
        study = json.loads((folder/"study.json").read_text())
        assert (study["fold"], study["config"]["candidate"]) == (fold,55)
        for j, seed in enumerate(SEEDS):
            ax = grid[i,j]
            style(ax)
            ax.set(xlim=(0,1000), ylim=(-5,105), xticks=(0,500,1000), yticks=(0,50,100))
            if i == 0:
                ax.set_title(f"Seed {seed}", loc="left")
            if j == 0:
                ax.set_ylabel(f"Fold {fold} (%)")
            init, orders = set(), {}
            for arm, ls in zip(NAMES, ("-","-","--","-.")):
                path = folder / arm / f"seed-{seed}"
                meta = json.loads((path/"run.json").read_text())
                assert meta["status"] == "COMPLETED" and meta["study_id"] == study["study_id"]
                init.add(meta["initialization"])
                epochs = read(path/"epochs.csv")
                for e in epochs:
                    pair = e["train_order"], e["val_order"]
                    assert orders.setdefault(e["epoch"],pair) == pair
                assert len(epochs) == meta["epoch"]
                train = np.array([100*float(e["train_acc"]) for e in epochs])
                off = np.array([float(e["silent_pct"]) for e in epochs])
                if arm == "leaky":
                    assert not off.any() and all(int(e["zero_body"]) == 0 for e in epochs)
                if arm == "mean":
                    assert np.isclose(train.max(), 100)
                data[fold,arm,seed] = (len(epochs),meta["best_epoch"],100*meta["best_val_acc"],
                                       train.max(),train[-50:].mean(),off[-50:].mean(),int((off>50).sum()))
                assert meta["best_val_acc"] == max(float(r["val_acc"]) for r in epochs)
                # Finestra causale di 10 epoche, accorciata nelle prime nove.
                idx = np.arange(1,len(train)+1)
                total = np.r_[0.,train.cumsum()]
                smooth = (total[idx] - total[(idx-10).clip(min=0)]) / idx.clip(max=10)
                ax.plot(idx, smooth, color=COLORS[arm], ls=ls, lw=1, label=NAMES[arm])
            assert len(init) == 1
        for arm in NAMES:
            for j, seed in enumerate(SEEDS):
                length, best, val, peak, tail, silent, n = data[fold,arm,seed]
                lines.append(row(fold if arm=="original" and j==0 else "",
                                 NAMES[arm] if j==0 else "", seed, length, best,
                                 num(val), num(peak), num(tail), num(silent), n))
            if arm!="leaky":
                lines.append(r"\addlinespace[2.5pt]")
        if i<2:
            lines.append(r"\midrule")
    save("dettaglio", lines)
    save("interventi", [row(NAMES[arm], *(num(mean(data[f,arm,s][k] for s in SEEDS))
                         for k in (2,4,5) for f in FOLDS)) for arm in NAMES])
    print("Epoche di ablation", sum(r[0] for r in data.values()))
    fig.subplots_adjust(left=.09,right=.975,bottom=.17,top=.93,wspace=.22,hspace=.19)
    fig.legend(*grid[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.text(.53,.097,"Epoca",ha="center")
    finish(fig, "interventi")


if __name__ == "__main__":
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    comparison(campaign("graphsage","base"), campaign("graphsage","fa"),
               campaign("graphsage-pyg142","fa"))
    gradients()
    interventions()
