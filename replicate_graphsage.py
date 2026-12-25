"""Piano A. Ripetere la selezione di GraphSAGE +FA con i seed 12 e 13."""

import argparse
import csv
import fcntl
from concurrent.futures import as_completed
from datetime import timedelta
from pathlib import Path

import torch

from campaign import execute
from campaign_store import completed_runs, fingerprint, new_manifest, read_manifest, selected_candidate
from dataset import load_enzymes, load_splits
from experiment_log import write_json
from parallel_runs import _run_one, worker_pool
from protocol import digest, groups
from summarize import summarize
from train import resolve_device


SEEDS = (12, 13)


def replica_manifest(source, seed):
    # La griglia resta ordinata come nella campagna originale, anche per gli spareggi.
    manifest = dict(source, parent=source["campaign_id"], script=digest(Path(__file__)),
                    protocol=dict(source["protocol"], selection_seed=seed))
    del manifest["campaign_id"]
    return dict(manifest, campaign_id=fingerprint(manifest))


def check_source(args):
    saved = read_manifest(args.source)
    spec = saved["protocol"]
    if (saved.get("operators") != "pyg142" or spec["selection_seed"] != 11
            or spec["final_seeds"] != [21, 22, 23]):
        raise ValueError("Serve la campagna pyg142 con selezione 11 e finali 21, 22, 23.")
    if not args.status:
        device = resolve_device(args.device)
        if device.type != "cpu" and args.workers > 1:
            raise ValueError("Per CUDA usa --workers 1.")
        current = new_manifest(device, args.threads, "pyg142")
        # Si può ispezionare un archivio scaricato su un altro interprete.
        # Prima di eseguire anche un solo training esigiamo l'identità completa.
        if args.dry_run and current["versions"] != saved["versions"]:
            print("Versioni locali diverse. Per eseguire servono", saved["versions"])
        for key in ("protocol", "device", "threads", "sources", "data", "versions"):
            if key == "versions" and args.dry_run:
                continue
            if saved[key] != current[key]:
                raise ValueError(f"Campagna di partenza incompatibile per {key}.")
    original = completed_runs(args.source, saved)
    summarize(spec, original, "graphsage")  # Verifica entrambe le serie di partenza.
    return saved, original


def train(root, manifest, jobs, workers):
    """Un lavoro per (fold, candidato, seed), indipendente dall'ordine di esecuzione."""
    if not jobs:
        return
    torch.set_num_threads(manifest["threads"])
    graphs = load_enzymes(force_reload=True)
    splits = load_splits(len(graphs))
    if len(splits) != manifest["protocol"]["folds"] or any(
            list(map(len, split)) != [486, 54, 60] for split in splits):
        raise ValueError("Split ENZYMES inattesi.")
    workers = min(workers, len(jobs))
    with worker_pool(workers, root, manifest, graphs, splits, execute) as pool:
        if pool is None:
            results = (execute(root, manifest, graphs, splits[g[2]], g, c, s) for g, c, s in jobs)
        else:
            futures = [pool.submit(_run_one, *job) for job in jobs]
            results = (future.result() for future in as_completed(futures))
        for i, row in enumerate(results, 1):
            print(f"{row['stage']} {i}/{len(jobs)} | fold {row['fold']} | "
                  f"candidato {row['candidate']} | seed {row['seed']}", flush=True)


def final_plan(spec, records):
    """Per ogni vincitore fissato sulla validation, indica dove trovare i tre finali."""
    owners, plan = {}, []
    for seed in (11, *SEEDS):
        for group in groups(spec, "graphsage", "fa"):
            best = selected_candidate(spec, group, records[seed][group])
            if best is None:
                raise ValueError("Selezione incompleta.")
            candidate = best["candidate"]
            # Il seed di selezione non entra nel riaddestramento da zero.
            # La prima selezione della stessa coppia fold/ID fornisce tutti i finali.
            owner = owners.setdefault((group, candidate), seed)
            plan.append(dict(selection_seed=seed, fold=group[2], candidate=candidate,
                             val_acc=best["val_acc"], finals_from=owner))
    return plan


def final_jobs(spec, plan, seed, records):
    jobs = []
    for row in plan:
        if row["selection_seed"] != seed:
            continue
        group = "graphsage", "fa", row["fold"]
        candidate = row["candidate"]
        for final in spec["final_seeds"]:
            exists = (candidate, final) in records[group]
            if row["finals_from"] == seed:
                if not exists:
                    jobs.append((group, spec["graphsage"][candidate - 1], final))
            elif exists:
                raise ValueError(f"Finale duplicato nel fold {group[2]} con seed {final}.")
    return jobs


def comparison(spec, records, plan):
    base = summarize(spec, records[11], "graphsage", "base")["series"][0]
    series, folds = [], []
    for seed in (11, *SEEDS):
        # I finali comuni sono riferimenti in memoria. I file e gli ID di campagna
        # restano quelli dell'esecuzione effettiva, anche quando si scaricano i log.
        merged = {}
        decisions = [row for row in plan if row["selection_seed"] == seed]
        for row in decisions:
            group = "graphsage", "fa", row["fold"]
            merged[group] = dict(records[seed][group])
            for final in spec["final_seeds"]:
                key = row["candidate"], final
                merged[group][key] = records[row["finals_from"]][group][key]
        result = summarize(spec, merged, "graphsage", "fa")
        metrics = result["series"][0]
        series.append(dict(metrics, selection_seed=seed,
                           wins_55=sum(r["candidate"] == 55 for r in decisions),
                           delta_base_pp=metrics["test_mean_pct"] - base["test_mean_pct"]))
        for fold, row in zip(result["folds"], decisions, strict=True):
            folds.append(dict(fold, selection_seed=seed, finals_from=row["finals_from"]))
    return dict(base=base, series=series, folds=folds)


def run(args, source, original):
    root = args.output_dir
    spec = source["protocol"]
    scope = list(groups(spec, "graphsage", "fa"))
    count = len(scope) * len(spec["graphsage"])
    maximum = len(scope) * len(spec["final_seeds"]) * len(SEEDS)
    print(f"GraphSAGE +FA pyg142 | {len(SEEDS)} × {count} selezioni | "
          f"da 0 a {maximum} nuovi finali", flush=True)
    if args.dry_run:
        return

    records = {11: original}
    manifests = {}
    pending = {}
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        manifest = manifests[seed] = replica_manifest(source, seed)
        if (folder / "campaign.json").exists():
            if read_manifest(folder) != manifest:
                raise ValueError(f"Replica incompatibile in {folder}.")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError(f"Manca il manifest in {folder}.")
        elif not args.status:
            folder.mkdir(exist_ok=True)
            write_json(folder / "campaign.json", manifest)
        done = records[seed] = completed_runs(folder, manifest)
        if done.keys() - set(scope):
            raise ValueError(f"Run estranei a GraphSAGE +FA in {folder}.")
        pending[seed] = [(g, c, seed) for g in scope for c in spec["graphsage"]
                         if (c["candidate"], seed) not in done.get(g, {})]
        print(f"Seed {seed} | selezioni verificate {count - len(pending[seed])}/{count}")

    # Congeliamo entrambe le griglie prima di programmare qualunque nuovo test.
    if args.status and any(pending.values()):
        rows = [r for s in SEEDS for group in records[s].values() for r in group.values()
                if r["stage"] == "selection"]
        if rows:
            remaining = sum(map(len, pending.values()))
            seconds = sum(r["total_seconds"] for r in rows) / len(rows) * remaining / args.workers
            print("Stima per le sole selezioni residue", timedelta(seconds=int(seconds)))
        return
    for seed, jobs in pending.items():
        if jobs:
            folder = root / f"seed-{seed}"
            train(folder, manifests[seed], jobs, args.workers)
            records[seed] = completed_runs(folder, manifests[seed])

    plan = final_plan(spec, records)
    if not args.status:
        write_json(root / "winners.json", plan)
    missing = 0
    for seed in SEEDS:
        jobs = final_jobs(spec, plan, seed, records[seed])
        reused = sum(r["selection_seed"] == seed and r["finals_from"] != seed for r in plan)
        print(f"Seed {seed} | fold con finali condivisi {reused}/{len(scope)} | "
              f"nuovi finali da eseguire {len(jobs)}", flush=True)
        if args.status:
            missing += len(jobs)
        elif jobs:
            folder = root / f"seed-{seed}"
            train(folder, manifests[seed], jobs, args.workers)
            records[seed] = completed_runs(folder, manifests[seed])
    if missing:
        return
    result = comparison(spec, records, plan)
    result["campaigns"] = {11: source["campaign_id"], **{s: m["campaign_id"] for s, m in manifests.items()}}
    if not args.status:
        write_json(root / "comparison.json", result)
        with (root / "folds.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=result["folds"][0])
            writer.writeheader()
            writer.writerows(result["folds"])
    for row in result["series"]:
        print(f"Seed {row['selection_seed']} | +FA {row['test_mean_pct']:.2f} ± "
              f"{row['test_std_pct']:.2f}% | Δ base {row['delta_base_pp']:+.2f} pp | "
              f"vittorie del 55 {row['wins_55']}/{len(scope)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/graphsage-pyg142"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/graphsage-fa-replicas"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.workers, args.threads) < 1:
        parser.error("Servono valori positivi per workers e threads.")
    root = args.output_dir
    if root.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(root.resolve()):
        parser.error("Servono cartelle separate per campagna e repliche.")
    if (args.resume or args.status) and not (root / ".study.lock").exists():
        parser.error("Studio inesistente. Per iniziare ometti --resume.")
    if not (args.resume or args.status or args.dry_run) and root.exists():
        parser.error("Directory esistente. Per riprendere usa --resume.")
    source, original = check_source(args)
    if args.status or args.dry_run:
        return run(args, source, original)
    if not args.resume:
        root.mkdir(parents=True)
    with (root / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Repliche già in esecuzione.")
        run(args, source, original)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
