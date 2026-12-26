"""Sensibilità della base GIN alla restrizione della griglia al pooling per somma."""
import argparse
import csv
import fcntl
import json
import os
from concurrent.futures import as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmark_parallel import quiet_execute
from campaign_store import (check_completed, compatible_enzymes_file, compatible_sources,
                            completed_runs, fingerprint, new_manifest, read_manifest)
from dataset import load_enzymes, load_splits
from experiment_log import write_json
from parallel_runs import _run_one, worker_pool
from protocol import digest, winner
from summarize import summarize


def select(spec, original):
    """Mantiene gli ID originali per rispettare la regola di spareggio del fork."""
    grid = [c for c in spec["gin"] if c["params"]["pooling"] == "sum"]
    restricted = dict(spec, gin=grid)
    plan, records, jobs = [], {}, []
    for fold in range(spec["folds"]):
        group = ("gin", "base", fold)
        source = original[group]
        seed = spec["selection_seed"]
        subset = {(c["candidate"], seed): source[c["candidate"], seed] for c in grid}
        best = winner(subset.values())
        full = winner([source[c["candidate"], seed] for c in spec["gin"]])
        cid = best["candidate"]
        reuse = cid == full["candidate"]
        plan.append(dict(fold=fold, original=full["candidate"], candidate=cid, reuse=reuse,
                         selection_val_acc=best["val_acc"], original_val_acc=full["val_acc"]))
        for final in spec["final_seeds"]:
            if reuse:
                subset[cid, final] = source[cid, final]
            else:
                jobs.append((group, spec["gin"][cid-1], final))
        records[group] = subset
    return restricted, plan, records, jobs


def prepare(source, root, *, status=False):
    saved = read_manifest(source)
    local = new_manifest(torch.device("cpu"), 1, "pyg142")
    if not compatible_sources(saved, local):
        raise ValueError("Sorgenti della campagna di partenza incompatibili.")
    for key in ("operators", "protocol", "device", "threads", "data"):
        if local[key] != saved[key]:
            raise ValueError(f"Campagna di partenza incompatibile per {key}")
    for key in ("torch", "pyg", "numpy"):
        if local["versions"][key] != saved["versions"][key]:
            raise ValueError(f"Versione diversa di {key}")
    original = completed_runs(source, saved)
    spec = local["protocol"]
    baseline = summarize(spec, original, "gin", "base")
    restricted, plan, records, jobs = select(spec, original)
    print("Cambi di vincitore (fold, ID iniziale, ID con somma)",
          [(r["fold"], r["original"], r["candidate"]) for r in plan if not r["reuse"]], flush=True)
    # Il manifest conserva la griglia completa per l'indicizzazione degli ID nei log.
    # Per il riepilogo usiamo esclusivamente i 64 candidati filtrati.
    local.pop("campaign_id")
    local.update(parent=saved["campaign_id"], pooling="sum", plan=plan,
                 script=digest(Path(__file__)), cpu_env={k: os.getenv(k) for k in
                 ("ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS", "OMP_NUM_THREADS",
                  "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    local["campaign_id"] = fingerprint(local)
    file = root / "study.json"
    if file.exists():
        old = json.loads(file.read_text())
        # Per il solo riepilogo di un archivio ENZYMES manteniamo l'ID
        # originale dopo il confronto dei sorgenti e di tutti gli altri campi.
        if status and old != local:
            if (fingerprint({k: v for k, v in old.items() if k != "campaign_id"}) != old["campaign_id"]
                    or not compatible_sources(old, local)
                    or not compatible_enzymes_file("gin_sum.py", old["script"], local["script"])):
                raise ValueError("Manifest o sorgenti dello studio incompatibili.")
            local.update({k: old[k] for k in ("sources", "script", "campaign_id")})
        if old != local:
            raise ValueError("Il controllo precedente non è compatibile con questa esecuzione.")
    else:
        if any(root.glob("**/summary.json")):
            raise ValueError("Trovati run senza studio associato.")
        write_json(file, local)
    return local, restricted, baseline, records, jobs


def collect(root, manifest, jobs):
    expected = {(g, c["candidate"], s) for g, c, s in jobs}
    done = {}
    for path in root.glob("**/summary.json"):
        row = json.loads(path.read_text())
        if row.get("campaign_id") != manifest["campaign_id"]:
            raise ValueError(f"Training estraneo allo studio in {path}")
        if row["status"] != "COMPLETED":
            continue
        group = check_completed(root, path.parent, manifest, row)
        key = group, row["candidate"], row["seed"]
        if key not in expected or key in done:
            raise ValueError(f"Training inatteso o duplicato in {path}")
        done[key] = row
    return done


def train(root, manifest, jobs, workers):
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    splits = load_splits(len(graphs))
    with worker_pool(workers, root, manifest, graphs, splits, quiet_execute) as pool:
        if pool is None:
            for group, candidate, seed in jobs:
                quiet_execute(root, manifest, graphs, splits[group[2]], group, candidate, seed)
        else:
            futures = [pool.submit(_run_one, *job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                print(f"{i}/{len(jobs)} | fold {row['fold']} | seed {row['seed']} | "
                      f"epoche {row['epochs_run']}", flush=True)


def run(args):
    root = args.output_dir
    torch.set_num_threads(1)
    manifest, restricted, baseline, records, jobs = prepare(args.source, root, status=args.status)
    done = collect(root, manifest, jobs)
    missing = [(g, c, s) for g, c, s in jobs if (g, c["candidate"], s) not in done]
    print(f"Training aggiuntivi completati {len(done)}/{len(jobs)}", flush=True)
    if missing:
        if args.status:
            return
        train(root, manifest, missing, min(args.workers, len(missing)))
        done = collect(root, manifest, jobs)
    for (group, cid, seed), row in done.items():
        records[group][cid, seed] = row
    result = summarize(restricted, records, "gin", "base")
    for current, old, decision in zip(result["folds"], baseline["folds"], manifest["plan"], strict=True):
        current.update(reused=decision["reuse"], original_candidate=old["candidate"],
                       original_test_mean_pct=old["test_mean_pct"],
                       delta_pp=current["test_mean_pct"] - old["test_mean_pct"])
    result.update(study_id=manifest["campaign_id"], parent=manifest["parent"],
                  pooling="sum", original=baseline["series"][0], new_runs=len(done))
    write_json(root / "gin-base-sum.json", result)
    with (root / "gin-base-sum-folds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["folds"][0].keys())
        writer.writeheader()
        writer.writerows(result["folds"])
    for label, series in (("Griglia completa", result["original"]), ("Solo somma", result["series"][0])):
        print(f"{label} | {series['test_mean_pct']:.2f} ± {series['test_std_pct']:.2f} %")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/gin-pyg142"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/gin-base-sum-pyg142"))
    parser.add_argument("--workers", type=int, default=9)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true", help="Verifica e riepiloga senza allenare")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Serve almeno un processo.")
    if args.resume or args.status:
        if not (args.output_dir / "study.json").is_file():
            parser.error("Studio inesistente.")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
