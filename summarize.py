"""Statistiche della Tabella 2. Le unità sono percentuali e punti percentuali."""

import argparse
import csv
from pathlib import Path

import numpy as np

from campaign_store import completed_runs, read_manifest, selected_candidate
from experiment_log import write_json
from protocol import DATASETS, MODELS, VARIANTS, groups


def summarize(spec, done, model=None, variant=None):
    """Il peso di ciascun fold è 1/10. Calcoliamo la dispersione fra le medie."""
    folds = []
    means = {}
    seeds = spec["final_seeds"]
    for group in groups(spec, model, variant):
        name, kind, fold = group
        records = done.get(group, {})
        best = selected_candidate(spec, group, records)
        if best is None or any((best["candidate"], seed) not in records for seed in seeds):
            raise ValueError(f"Campagna incompleta per {group}. Controlla campaign.py --status.")
        final = [records[best["candidate"], seed] for seed in seeds]
        scores = [100 * r["test_acc"] for r in final]
        mean = float(np.mean(scores))
        means.setdefault((name, kind), []).append(mean)
        folds.append({
            "model": name, "variant": kind, "fold": fold, "candidate": best["candidate"],
            "selection_val_pct": 100 * best["val_acc"],
            **{f"test_seed_{seed}_pct": score for seed, score in zip(seeds, scores)},
            "train_mean_pct": 100 * float(np.mean([r["train_acc"] for r in final])),
            "test_mean_pct": mean,
        })
    series = []
    for (name, kind), values in means.items():
        training = [r["train_mean_pct"] for r in folds if r["model"] == name and r["variant"] == kind]
        series.append({"model": name, "variant": kind, "train_mean_pct": float(np.mean(training)),
                       "train_std_pct": float(np.std(training, ddof=0)),
                       "test_mean_pct": float(np.mean(values)),
                       "test_std_pct": float(np.std(values, ddof=0))})
    differences = {}
    if variant is None:
        for name in ([model] if model else MODELS):
            delta = np.subtract(means[name, "fa"], means[name, "base"])
            differences[name] = {"per_fold_pp": delta.tolist(), "mean_pp": float(delta.mean())}
    return {"series": series, "fa_minus_base": differences, "folds": folds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    root = args.output_dir or Path("results") / ("nci1-pyg142" if args.dataset == "NCI1" else "benchmark")
    manifest = read_manifest(root)
    dataset = manifest["protocol"]["dataset"]
    if args.dataset and args.dataset != dataset:
        parser.error(f"Il manifest in {root} riguarda {dataset}.")
    done = completed_runs(root, manifest)
    result = summarize(manifest["protocol"], done, args.model, args.variant)
    result["campaign_id"] = manifest["campaign_id"]
    result["operators"] = manifest.get("operators", "modern")
    print("Dataset:", dataset)
    # Conserviamo lo schema usato dai controlli dei report ENZYMES pubblicati.
    if dataset != "ENZYMES":
        result["dataset"] = dataset
        for fold in result["folds"]:
            fold["dataset"] = dataset
    print("Operatori:", result["operators"])
    for fold in result["folds"]:
        fold["operators"] = result["operators"]
    # Una tabella parziale non deve sostituire quella delle quattro serie.
    stem = "-".join(x for x in ("table2", args.model, args.variant) if x)
    write_json(root / f"{stem}.json", result)
    with (root / f"{stem}-folds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result["folds"][0]))
        writer.writeheader()
        writer.writerows(result["folds"])
    for row in result["series"]:
        print(f"{row['model']} {row['variant']} | {row['test_mean_pct']:.2f} ± {row['test_std_pct']:.2f} %")
    for model, delta in result["fa_minus_base"].items():
        print(f"{model} FA − base | {delta['mean_pp']:+.2f} punti percentuali")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
