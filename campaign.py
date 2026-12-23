"""Campagna ENZYMES. Eseguire --dry-run per vedere il piano senza addestrare."""

import argparse
import fcntl
import os
from datetime import timedelta
from pathlib import Path

import torch

from campaign_store import (artifact_hashes, completed_runs, new_manifest, read_manifest,
                            resume_manifest, selected_candidate)
from dataset import load_enzymes, load_splits
from experiment_log import experiment, write_json
from parallel_runs import parallel_stage, worker_pool
from protocol import MODELS, OPERATORS, VARIANTS, groups, protocol, run_config
from train import prepare_run, resolve_device, run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--fold", type=int, nargs="+", choices=range(10))
    parser.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="Thread PyTorch per singolo training.")
    parser.add_argument("--workers", type=int, default=1, help="Training CPU indipendenti in parallelo.")
    parser.add_argument("--operators", choices=OPERATORS,
                        help="Semantica dei layer. In ripresa si legge dal manifest.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--selection-only", action="store_true", help="Esclude i tre run finali.")
    parser.add_argument("--max-runs", type=int, help="Limita i nuovi training, senza ridurre la griglia.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Conta i training previsti senza scrivere.")
    mode.add_argument("--status", action="store_true", help="Controlla i risultati esistenti.")
    mode.add_argument("--resume", action="store_true", help="Salta solo i run completati e verificati.")
    args = parser.parse_args()
    if args.output_dir is None:
        folder = "benchmark-pyg142" if args.operators == "pyg142" else "benchmark"
        args.output_dir = Path("results") / folder
    if args.fold and len(set(args.fold)) != len(args.fold):
        parser.error("Fold ripetuto.")
    if args.workers < 1 or args.threads < 1 or (args.max_runs is not None and args.max_runs < 1):
        parser.error("workers, threads e max-runs devono essere positivi.")
    if args.workers > 1 and resolve_device(args.device).type != "cpu":
        parser.error("Il parallelismo fra run è disponibile su CPU. Per CUDA usa --workers 1.")
    if args.workers * args.threads > len(os.sched_getaffinity(0)):
        print("Attenzione: più thread richiesti che CPU logiche disponibili.")
    return args


def report(spec, scope, done, selection_only, workers=1):
    candidates = sum(len(spec[model]) for model, _, _ in scope)
    finals = 0 if selection_only else len(scope) * len(spec["final_seeds"])
    rows = [r for group in scope for r in done.get(group, {}).values()
            if not selection_only or r["stage"] == "selection"]
    remaining = candidates + finals - len(rows)
    print(f"Selezione {candidates} | finali {finals} | totale {candidates + finals} | "
          f"completati {len(rows)} | mancanti {remaining}", flush=True)
    if rows and remaining:
        seconds = sum(r["total_seconds"] for r in rows) / len(rows) * remaining / min(workers, remaining)
        print("Tempo residuo indicativo sulla media dei run conclusi", timedelta(seconds=int(seconds)))
    return remaining


def execute(root, manifest, graphs, split, group, candidate, seed, *, workers=1, stopping=None):
    model, variant, _ = group
    config = run_config(manifest, root, group, candidate, seed)
    config["workers"] = workers
    if "execution_sources" in manifest:
        config["execution_sources"] = manifest["execution_sources"]
    with experiment(config, model, variant) as (folder, summary):
        device = prepare_run(config, model, variant, folder, summary)
        run(config, graphs, split, model, variant, device, folder, summary, stopping=stopping)
        summary["artifacts"] = artifact_hashes(folder)
    return summary


def launch(args, manifest, scope, done):
    root, spec = args.output_dir, manifest["protocol"]
    workers = args.workers
    remaining = report(spec, scope, done, args.selection_only, workers)
    if not remaining:
        return
    torch.set_num_threads(manifest["threads"])
    # Rigeneriamo la cache PyG dallo ZIP verificato una volta per avvio.
    graphs = load_enzymes(force_reload=True)
    splits = load_splits(len(graphs))
    if len(splits) != spec["folds"] or any(list(map(len, split)) != [486, 54, 60] for split in splits):
        raise ValueError("Split ENZYMES diversi da quelli attesi.")
    workers = min(workers, remaining, args.max_runs or remaining)
    print(f"Processi disponibili {workers} | thread per processo {manifest['threads']}", flush=True)
    with worker_pool(workers, root, manifest, graphs, splits, execute) as pool:
        run_stages(args, manifest, scope, done, graphs, splits, pool, workers)


def run_stages(args, manifest, scope, done, graphs, splits, pool, workers):
    """Solo il coordinatore sceglie i candidati, il vincitore e i seed finali."""
    root, spec = args.output_dir, manifest["protocol"]
    launched = 0
    for group in scope:
        model, variant, fold = group
        records = done.setdefault(group, {})
        for stage in ("selection", "assessment"):
            if stage == "selection":
                jobs = [(c, spec["selection_seed"]) for c in spec[model]]
            else:
                best = selected_candidate(spec, group, records)
                candidate = spec[model][best["candidate"] - 1]
                target = root / "winners" / model / variant
                target.mkdir(parents=True, exist_ok=True)
                write_json(target / f"fold-{fold}.json", {
                    "config": candidate, "val_acc": best["val_acc"], "best_epoch": best["best_epoch"],
                    "campaign_id": manifest["campaign_id"], "operators": manifest.get("operators", "modern"),
                })
                if args.selection_only:
                    break
                jobs = [(candidate, seed) for seed in spec["final_seeds"]]
            jobs = [(c, s) for c, s in jobs if (c["candidate"], s) not in records]
            if not jobs:
                continue
            if launched == args.max_runs:
                print("Limite di nuovi training raggiunto. Riprendere con --resume.")
                return
            if args.max_runs is not None:
                jobs = jobs[:args.max_runs - launched]
            launched += len(jobs)
            if pool is None:
                results = (((c["candidate"], s), execute(root, manifest, graphs, splits[fold], group, c, s))
                           for c, s in jobs)
            else:
                results = parallel_stage(pool, workers, group, jobs)
            for key, result in results:
                records[key] = result
                report(spec, scope, done, args.selection_only, workers)
            # Una griglia troncata dal budget non ha ancora un vincitore.
            if stage == "selection" and selected_candidate(spec, group, records) is None:
                print("Limite di nuovi training raggiunto. Riprendere con --resume.")
                return


def main():
    args = parse_args()
    root = args.output_dir
    operators = args.operators or "modern"
    if args.resume or args.status:
        saved = read_manifest(root)
        operators = saved.get("operators", "modern")
        if args.operators and args.operators != operators:
            raise SystemExit(f"Campagna incompatibile: operatori salvati {operators}.")
    print(f"Operatori: {operators}")
    spec = protocol()
    scope = list(groups(spec, args.model, args.variant, args.fold))
    if args.dry_run:
        report(spec, scope, {}, args.selection_only, args.workers)
        return
    if args.status:
        scope = list(groups(saved["protocol"], args.model, args.variant, args.fold))
        report(saved["protocol"], scope, completed_runs(root, saved), args.selection_only, args.workers)
        return
    manifest = new_manifest(resolve_device(args.device), args.threads, operators)
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".campaign.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Campagna già attiva in questa directory.")
        path = root / "campaign.json"
        if path.exists():
            if not args.resume:
                raise SystemExit("Campagna esistente. Usa --resume oppure un'altra --output-dir.")
            manifest = resume_manifest(root, manifest)
        else:
            if args.resume or any(p != Path(lock.name) for p in root.iterdir()):
                raise SystemExit("Manca campaign.json. Per una nuova campagna usa una directory vuota.")
            write_json(path, manifest)
        launch(args, manifest, scope, completed_runs(root, manifest))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
