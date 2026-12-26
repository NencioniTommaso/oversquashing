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


def campaign(folder, variant, model="graphsage"):
    root = RES / folder
    grid = json.loads((root / "campaign.json").read_text())["protocol"][model]
    n = len(grid)
    runs = [r for r in read(root / "experiments.csv")
            if r["variant"] == variant and r["status"] == "COMPLETED"]
    assert len(runs) == 10 * (n + len(SEEDS)), f"{root} / {variant}: campagna incompleta o duplicata"
    data = []
    for fold in range(10):
        group = [r for r in runs if int(r["fold"]) == fold]
        sel = [r for r in group if r["stage"] == "selection"]
        assert len(sel) == n and {int(r["candidate"]) for r in sel} == set(range(1, n + 1))
        assert all(int(r["seed"]) == 11 for r in sel)
        def rank(r):
            return float(r["val_acc"]), int(r["candidate"])

        best = max(sel, key=rank)
        final = sorted((r for r in group if r["stage"] == "assessment"), key=lambda r: r["seed"])
        assert [int(r["seed"]) for r in final] == list(SEEDS)
        assert all(r["candidate"] == best["candidate"] for r in final)
        tests = [100 * float(r["test_acc"]) for r in final]
        for r in final:
            r["peak"] = max(100 * float(x["train_acc"]) for x in read(root/r["run_dir"]/"metrics.csv"))
        data.append(dict(fold=fold, cid=int(best["candidate"]), sel=100*float(best["val_acc"]),
                         val=mean(100*float(r["val_acc"]) for r in final), runs=final,
                         test=mean(tests), tests=tests))
        if model == "gin":
            # La restrizione del pooling ricalcola solo la selezione, mai il test.
            sums = [r for r in sel if grid[int(r["candidate"])-1]["params"]["pooling"] == "sum"]
            assert len(sums) == 64
            restricted = max(sums, key=rank)
            counts = sorted(round(54*float(r["val_acc"])) for r in sel)
            data[-1].update(layers=grid[int(best["candidate"])-1]["params"]["num_layers"],
                            sum_id=int(restricted["candidate"]), sum_val=100*float(restricted["val_acc"]),
                            margin=counts[-1]-counts[-2], grid=mean(100*float(r["val_acc"]) for r in sel))
    scores = [r["test"] for r in data]
    name = f"table2-{model}.json" if folder.endswith("pyg142") else f"table2-{model}-{variant}.json"
    series = json.loads((root / name).read_text())["series"]
    ref, = (r for r in series if r["variant"] == variant)
    np.testing.assert_allclose([mean(scores), pstdev(scores)],
                               [ref["test_mean_pct"], ref["test_std_pct"]], atol=1e-8, rtol=0)
    print(folder, variant, num(mean(scores)), num(pstdev(scores)))
    return data


def validation_pooling():
    """Confronta le configurazioni GIN base che differiscono solo nel pooling."""
    root = RES / "gin-pyg142"
    grid = json.loads((root / "campaign.json").read_text())["protocol"]["gin"]
    pairs = {}
    for candidate in grid:
        params = candidate["params"].copy()
        pooling = params.pop("pooling")
        key = candidate["batch_size"], candidate["monitor"], tuple(sorted(params.items()))
        pairs.setdefault(key, {})[pooling] = candidate["candidate"]
    assert len(pairs) == 64 and all(set(pair) == {"mean", "sum"} for pair in pairs.values())
    counts = {(int(r["fold"]), int(r["candidate"])): round(54 * float(r["val_acc"]))
              for r in read(root / "experiments.csv") if r["variant"] == "base"
              and r["stage"] == "selection" and r["status"] == "COMPLETED" and r["seed"] == "11"}
    # Ogni coppia ha lo stesso fold e lo stesso seed di selezione.
    scores = np.array([[counts[fold, pair["mean"]], counts[fold, pair["sum"]]]
                       for fold in range(10) for pair in pairs.values()])
    delta = scores[:, 1] - scores[:, 0]
    print("GIN base, validation con media e somma", scores.mean(axis=0) * 100 / 54)
    print("Somma migliore, pari, peggiore", sum(delta > 0), sum(delta == 0), sum(delta < 0))


def gin_sum(base):
    """Ricostruisce le dieci medie dai CSV delle due esecuzioni su CPU."""
    root = RES / "gin-base-sum-pyg142"
    local = [r for r in read(root / "experiments.csv") if r["status"] == "COMPLETED"]
    result = json.loads((root / "gin-base-sum.json").read_text())
    lines, scores = [], []
    for old, new in zip(base, result["folds"], strict=True):
        fold = old["fold"]
        assert fold == new["fold"] and old["sum_id"] == new["candidate"]
        assert old["cid"] == new["original_candidate"]
        changed = old["cid"] != old["sum_id"]
        assert changed != new["reused"]
        rows = [r for r in local if int(r["fold"]) == fold]
        if changed:
            rows.sort(key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in rows] == list(SEEDS)
            assert all(int(r["candidate"]) == old["sum_id"] for r in rows)
            tests = [100 * float(r["test_acc"]) for r in rows]
            # L'accuracy per batch è float32. Stesso totale di risposte
            # corrette sui tre seed implica zero punti anche con arrotondamenti.
            net = sum(round(60 * t / 100) - round(60 * ref / 100)
                      for t, ref in zip(tests, old["tests"], strict=True))
            delta = f"{100 * net / (60 * len(SEEDS)):+.2f}".replace(".", ",") if net else "0,00"
            lines.append(row(fold, old["cid"], old["sum_id"], num(old["test"]),
                             *(num(t) for t in tests), num(mean(tests)), delta))
        else:
            assert not rows
            tests = old["tests"]
        scores.append(mean(tests))
        np.testing.assert_allclose(tests, [new[f"test_seed_{s}_pct"] for s in SEEDS], atol=1e-8, rtol=0)
    assert 3 * len(lines) == len(local) == result["new_runs"]
    ref, = result["series"]
    np.testing.assert_allclose([mean(scores), pstdev(scores)],
                               [ref["test_mean_pct"], ref["test_std_pct"]], atol=1e-8, rtol=0)
    print("GIN base con sola somma", num(mean(scores)), num(pstdev(scores)))
    save("gin-somma", lines)


def gin_comparison():
    base, fa = (campaign("gin-pyg142", v, "gin") for v in ("base", "fa"))
    validation_pooling()
    gin_sum(base)
    lines, deltas = [], []
    for b, a in zip(base, fa, strict=True):
        diff = np.subtract(a["tests"], b["tests"])
        deltas.append(diff)
        lines.append(row(b["fold"], b["cid"], b["layers"], *(num(x) for x in b["tests"]),
                         num(b["test"]), a["cid"], a["layers"], *(num(x) for x in a["tests"]),
                         num(a["test"]), f"{diff.mean():+.2f}".replace(".", ",")))
    save("gin", lines)
    for group in (base, fa):
        print("Validation GIN (griglia, selezione, sola somma, finali)",
              *(num(mean(r[k] for r in group)) for k in ("grid", "sel", "sum_val", "val")))
        print("Vincitori diversi con sola somma (fold, ID)",
              [(r["fold"], r["sum_id"]) for r in group if r["sum_id"] != r["cid"]])
    print("Margini sui 54 grafi di validation", [r["margin"] for r in base + fa])
    deltas = np.array(deltas)
    averages = deltas.mean(axis=1)
    print("Differenze per seed", deltas.mean(axis=0), "media e dispersione", averages.mean(), averages.std())
    print("Togliendo un fold", (averages.sum() - averages)/9)
    paired_plot(deltas, "gin")


def paired_plot(deltas, name):
    """Una colonna per fold, un simbolo per seed e un segmento per la media."""
    averages = deltas.mean(axis=1)
    fig, ax = plt.subplots(figsize=(6.3, 2.45))
    folds = np.arange(10)
    style(ax)
    ax.axhline(0, color="0.35", lw=.85)
    ax.vlines(folds, deltas.min(axis=1), deltas.max(axis=1), color="0.75", lw=1.1)
    for j, (marker, color) in enumerate(zip(("o", "^", "s"), (TEAL, BLUE, RED))):
        ax.scatter(folds + (j-1)*.14, deltas[:, j], s=18, color=color, marker=marker,
                   lw=0, label=f"Seed {SEEDS[j]}", zorder=3)
    ax.hlines(averages, folds-.3, folds+.3, lw=1.8, color=INK, label="Media del fold", zorder=4)
    upper = 20 if deltas.max() > 15 else 15
    ax.set(xticks=folds, xlim=(-.55,9.55), ylim=(-25, upper + 1.5 if name == "graphsage" else upper), yticks=range(-25,upper+1,5),
           xlabel="Fold", ylabel="Test +FA meno base (punti)")
    if name == "gin":
        ax.legend(loc="lower right", ncol=2, frameon=False, handletextpad=.35, columnspacing=1.1)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=4, frameon=False)
    fig.tight_layout(pad=.2)
    finish(fig, name)


def paired_graphsage(base, fa):
    # Il conteggio sui 60 grafi elimina i falsi scarti dovuti al float32.
    b, a = [np.rint(np.array([r["tests"] for r in group]) * 60 / 100).astype(int)
            for group in (base, fa)]
    delta = (a - b) * 100 / 60
    paired_plot(delta, "graphsage")
    print("GraphSAGE pyg142, risposte corrette", b.sum(), a.sum())
    print("Differenze per seed", delta.mean(axis=0), "per fold", delta.mean(axis=1))
    print("Dispersione tra fold e mediana dei delta", delta.mean(axis=1).std(), np.median(delta.mean(axis=1)))
    print("Dispersione interna", *(np.sqrt(x.var(axis=1).mean()) * 100 / 60 for x in (b, a)))
    weak = np.array([[r["peak"] < 39 for r in f["runs"]] for f in fa])
    assert min(r["peak"] for f in base for r in f["runs"]) > 96
    for mask in (weak, ~weak):
        print("Coppie, risposte corrette base e FA, contributo", mask.sum(), b[mask].sum(),
              a[mask].sum(), delta[mask].sum()/delta.size)
    print("Senza ciascun fold", (delta.sum() - delta.sum(axis=1)) / 27)
    for c in (55, 57):
        for variant in ("base", "fa"):
            root = RES / "graphsage-pyg142"
            rows = [r for r in read(root / "experiments.csv") if r["variant"] == variant
                    and r["stage"] == "selection" and int(r["candidate"]) == c and r["status"] == "COMPLETED"]
            assert len(rows) == 10
            peaks = [max(float(e["train_acc"]) for e in read(root/r["run_dir"]/"metrics.csv")) for r in rows]
            print("ID", c, variant, "validation", num(100 * mean(float(r["val_acc"]) for r in rows)),
                  "training al 100%", sum(p == 1 for p in peaks))
    return delta.mean(axis=1)


def comparison(base, modern, historical_base, historical):
    deltas = paired_graphsage(historical_base, historical)
    folds, seeds = [], []
    for b, m, hb, h, d in zip(base, modern, historical_base, historical, deltas, strict=True):
        folds.append(row(h["fold"], b["cid"], num(b["test"]), m["cid"], num(m["test"]),
                         hb["cid"], *(num(x) for x in hb["tests"]), num(hb["test"]),
                         h["cid"], *(num(x) for x in h["tests"]), num(h["test"]),
                         f"{d:+.2f}".replace(".", ",") if d else "0,00"))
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


def replicas():
    """Usa i checkpoint e le griglie controllati da report.verifica_repliche."""
    root = RES / "analisi-repliche-graphsage"
    records = read(root / "fold.csv")
    selections = read(root / "selezioni.csv")
    ref = json.loads((RES / "graphsage-fa-replicas/comparison.json").read_text())
    assert len(records) == 30 and len(selections) == 2160
    table, by_seed = [], {}
    for stats in ref["series"]:
        seed = stats["selection_seed"]
        rows = [r for r in records if int(r["selection_seed"]) == seed]
        assert [int(r["fold"]) for r in rows] == list(range(10))
        by_seed[seed] = rows
        scores = [float(r["test_pct"]) for r in rows]
        delta = mean(float(r["delta_pp"]) for r in rows)
        # Le predizioni sono intere, mentre il benchmark arrotonda a float32
        # le percentuali per batch prima di ricomporre i conteggi.
        np.testing.assert_allclose([mean(scores), pstdev(scores), delta],
                                   [stats["test_mean_pct"], stats["test_std_pct"], stats["delta_base_pp"]],
                                   atol=2e-6, rtol=0)
        vals = [num(mean(float(r[key]) for r in rows))
                for key in ("selected_pct", "other_pct", "final_val_pct")]
        table.append(row(seed, *vals, sum(int(r["weak"]) for r in rows),
                         num(mean(scores)), num(pstdev(scores)), f"{delta:+.2f}".replace(".", ",")))
    save("repliche", table)
    detail = []
    for f in range(10):
        fields = []
        for seed in (11, 12, 13):
            r = by_seed[seed][f]
            fields.extend([r["candidate"], num(r["test_pct"]), r["weak"]])
        detail.append(row(f, *fields))
    save("repliche-fold", detail)
    controls = []
    for cid in (49, 51, 55, 57):
        runs = [r for r in selections if int(r["candidate"]) == cid]
        assert len(runs) == 30
        peaks = [float(r["peak_pct"]) for r in runs]
        controls.append(row(cid, "somma" if cid in (49, 55) else "media", 32 if cid < 55 else 64,
                            sum(x < 39 for x in peaks), sum(x == 100 for x in peaks),
                            num(mean(float(r["val_pct"]) for r in runs))))
    save("repliche-controlli", controls)

    fig, ax = plt.subplots(figsize=(6.3, 2.45))
    style(ax)
    x = np.arange(10)
    base = [int(r["base"]) / 1.8 for r in by_seed[11]]
    ax.hlines(base, x - .35, x + .35, color=INK, lw=1.6, label="Base fissa", zorder=2)
    for seed, color, marker in ((11, BLUE, "o"), (12, TEAL, "^"), (13, RED, "s")):
        rows = by_seed[seed]
        y = [float(r["test_pct"]) for r in rows]
        ax.scatter(x + (seed - 12) * .19, y, color=color, marker=marker, s=22,
                   edgecolor="white", lw=.4, label=f"+FA, seed {seed}", zorder=3)
    ax.set(xticks=x, xlim=(-.55, 9.55), ylim=(30, 75), yticks=range(30, 76, 10),
           xlabel="Fold", ylabel="Accuracy di test (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4, frameon=False,
              columnspacing=1.45, handletextpad=.45, borderaxespad=0)
    fig.tight_layout(pad=.2)
    finish(fig, "repliche")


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


def crossed_seeds():
    """Usa i controlli sui checkpoint generati da report.verifica_incrocio."""
    root = RES / "analisi-incrocio-graphsage"
    cells = read(root / "celle.csv")
    seeds = (11, 12, 13)
    assert [(int(c["init"]), int(c["order"])) for c in cells] == [(i,j) for i in seeds for j in seeds]
    arrays = [np.array([float(c[key]) for c in cells]).reshape(3,3)
              for key in ("peak_common_pct", "val_pct")]
    matrices = []
    for arr in arrays:
        arr = np.vstack([arr, arr.mean(axis=0)])
        matrices.append(np.column_stack([arr, arr.mean(axis=1)]))
    lines = []
    for k, label in enumerate([*seeds, "Media"]):
        if k == 3:
            lines.append(r"\midrule")
        lines.append(row(label, *(num(x) for matrix in matrices for x in matrix[k])))
    save("incrocio", lines)
    save("incrocio-quote", [
        row(label, *(num(r[key]) for key in ("init_pct", "order_pct", "residual_pct")))
        for label, r in zip(("Picco di training", "Validation"), read(root / "quote.csv"), strict=True)])
    detail = []
    for c in cells:
        if c["order"] == "11" and detail:
            detail.append(r"\midrule")
        detail.append(row(c["init"], c["order"], c["epochs"], c["best_epoch"], c["first_zero"],
                          c["first_half"], num(c["best_train_pct"]), c["resume_silent"],
                          num(c["resume_train_pct"]), c["zero_batches"]))
    save("incrocio-stati", detail)
    save("incrocio-pareggi", [
        row(r["epoch"], r["validation_seed"], r["first32"], r["last22"],
            f'{100*float(r["val_acc"]):.8f}'.replace(".", ","))
        for r in read(root / "ordini-validation.csv")])

    data = read(root / "epoche.csv")
    assert len(data) == sum(int(c["epochs"]) for c in cells)
    curves = {j: [r for r in data if r["init"] == "13" and int(r["order"]) == j] for j in seeds}
    save("incrocio-crollo", [
        row(r["epoch"], num(100*float(r["train_acc"])), num(r["active"]), num(r["silent_pct"]),
            num(r["median_grad"]), num(r["max_grad"]), f'{float(r["max_delta"]):.4f}'.replace(".", ","))
        for r in curves[13] if 643 <= int(r["epoch"]) <= 649])
    fig, grid = plt.subplots(2, 2, figsize=(6.3, 3.8), sharex="col")
    for j, color, ls in zip(seeds, (TEAL, RED, BLUE), ("--", "-", "-.")):
        series = curves[j]
        x = np.arange(1, len(series)+1)
        assert all(int(r["epoch"]) == e for r,e in zip(series,x,strict=True))
        kwargs = dict(color=color, ls=ls, lw=1.2, label=f"Ordine {j}")
        for axis, key in zip(grid[:,0], ("active", "median_grad")):
            axis.plot(x[:40], [float(r[key]) for r in series[:40]], **kwargs)
        train = np.array([100*float(r["train_acc"]) for r in series])
        smooth = np.convolve(train, np.ones(10), mode="full")[:len(x)] / np.minimum(x,10)
        grid[0,1].plot(x, smooth, **kwargs)
        grid[1,1].plot(x, [float(r["silent_pct"]) for r in series], **kwargs)
    titles = ("A    Unità attive per grafo", "B    Accuracy di training (%)",
              "C    Norma del gradiente", "D    Grafi con vettore nullo (%)")
    for ax, title in zip(grid.flat, titles):
        style(ax)
        ax.set_title(title, loc="left")
    grid[0,0].set(ylim=(0,32), yticks=[0,10,20,30], xlim=(1,40), xticks=[1,10,20,30,40])
    grid[1,0].set_yscale("log")
    grid[1,0].yaxis.set_minor_locator(NullLocator())
    for ax in grid[:,1]:
        ax.set(ylim=(-4,104), yticks=[0,25,50,75,100], xlim=(0,1000), xticks=[0,200,400,600,800,1000])
    for ax in grid[1]:
        ax.set_xlabel("Epoca")
    fig.legend(*grid[0,0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.93, hspace=.34, wspace=.23)
    finish(fig, "incrocio")


def adam_comparison():
    directory = RES / "analisi-adam" / "confronto"
    training, pairs = read(directory / "training.csv"), read(directory / "coppie.csv")
    assert len(training) == 36 and len(pairs) == 18

    def indexed(rows, variant):
        return {(r["init"], r["order"]): r for r in rows if r["variant"] == variant}

    def signed(value):
        return f"${int(value):+d}$" if int(value) else "0"

    base, fa = (indexed(pairs, v) for v in ("base", "fa"))
    modern, historical = (indexed([r for r in training if r["method"] == m], "fa")
                          for m in ("modern", "historical"))
    lines = []
    for key in sorted(fa):
        new, old = modern[key], historical[key]
        delta = f"{float(fa[key]['delta_peak_pp']):+.2f}".replace(".", "{,}")
        lines.append(row(*key, num(new["peak_common_pct"]), num(old["peak_common_pct"]),
                         f"${delta}$", new["val_hits"], old["val_hits"],
                         signed(fa[key]["delta_val_hits"]), signed(base[key]["delta_val_hits"])))
    save("adam", lines)
    # Pesi e ordine 13. Le percentuali sono quelle effettive di ciascuna epoca.
    fig, grid = plt.subplots(1, 2, figsize=(6.3, 2.45), sharey=True)
    for method, color, label, ls in (("modern", INK, "Moderno", "-"),
                                      ("historical", RED, "Storico", "--")):
        path = RES / "graphsage-adam" / "fa" / "init-13" / "order-13" / method
        epochs = [r for r in read(path / "epochs.csv") if 600 <= int(r["epoch"]) <= 820]
        x = [int(r["epoch"]) for r in epochs]
        assert x == list(range(600, 821))
        for ax, metric, scale in zip(grid, ("train_acc", "silent_pct"), (100, 1)):
            ax.plot(x, [scale * float(r[metric]) for r in epochs],
                    label=label, color=color, ls=ls, lw=1.15)
    for ax, title in zip(grid, ("A    Accuracy di training (%)", "B    Grafi con vettore nullo (%)")):
        style(ax)
        ax.set_title(title, loc="left")
        ax.set(xlim=(600, 820), xticks=[600, 650, 700, 750, 800], ylim=(-4, 104),
               yticks=[0, 25, 50, 75, 100], xlabel="Epoca")
    fig.legend(*grid[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.07, right=.985, bottom=.31, top=.88, wspace=.12)
    finish(fig, "adam")


if __name__ == "__main__":
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    comparison(campaign("graphsage","base"), campaign("graphsage","fa"),
               campaign("graphsage-pyg142","base"), campaign("graphsage-pyg142","fa"))
    replicas()
    crossed_seeds()
    adam_comparison()
    gin_comparison()
    gradients()
    interventions()
