"""Confronto CPU a lavoro fisso per GIN e GraphSAGE. Solo selezione, mai test."""

import argparse
import csv
import fcntl
import json
import os
import random
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import torch

from campaign import execute
from campaign_store import completed_runs, fingerprint, new_manifest, read_manifest
from dataset import load_dataset, load_splits
from experiment_log import rebuild_registry, write_json
from parallel_runs import parallel_stage, worker_pool
from protocol import DATASETS, MODELS, OPERATORS, VARIANTS, default_operators, digest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 6, 8, 12],
                        help="Il primo valore è il riferimento per lo speedup.")
    parser.add_argument("--dataset", choices=DATASETS, default="ENZYMES")
    parser.add_argument("--model", choices=MODELS, default="gin")
    parser.add_argument("--operators", choices=OPERATORS)
    parser.add_argument("--variant", choices=(*VARIANTS, "both"), default="base")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=1, help="Giri con ordine dei worker ruotato.")
    parser.add_argument("--candidates", type=int,
                        help="Campione bilanciato. Multiplo di 8 per GIN, 12 per GraphSAGE.")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/parallel"),
                        help="Cartella madre delle prove, ciascuna con timestamp.")
    parser.add_argument("--resume", type=Path, help="Directory con plan.json da riprendere a parità di opzioni.")
    args = parser.parse_args(argv)
    if min(*args.workers, args.threads, args.epochs, args.repeats) <= 0:
        parser.error("Worker, thread, epoche e ripetizioni devono essere positivi.")
    args.operators = args.operators or default_operators(args.dataset)
    if args.candidates is None and (args.dataset == "NCI1" or args.model == "graphsage"):
        args.candidates = 24
    step, limit = (8, 128) if args.model == "gin" else (12, 72)
    if args.candidates is not None and (not step <= args.candidates <= limit or args.candidates % step):
        parser.error(f"--candidates deve essere un multiplo di {step} tra {step} e {limit}.")
    if max(args.workers) > (args.candidates or 24):
        parser.error("Servono almeno tanti candidati quanti sono i worker.")
    return args


def sample_candidates(spec, count, model="gin"):
    if count is None:
        return spec[model][:24]
    # Gli ID consecutivi condividono architettura e batch. Per ogni coppia
    # estraiamo lo stesso numero di candidati e conserviamo gli ID del benchmark.
    groups = defaultdict(list)
    for candidate in spec[model]:
        params = candidate["params"]
        # Per GraphSAGE anche il costo di add, max e mean può essere diverso.
        groups[candidate["batch_size"], params["num_layers"], params["hidden_dim"],
               params.get("aggregation")].append(candidate)
    if count % len(groups) or any(len(group) < count // len(groups) for group in groups.values()):
        raise ValueError(f"Campione incompatibile con la griglia {model}.")
    rng = random.Random(spec["selection_seed"])
    sample = []
    for group in groups.values():
        sample.extend(rng.sample(group, count // len(groups)))
    return sorted(sample, key=lambda c: c["candidate"])


def schedule(workers, repeats):
    # Con tre valori e tre giri, ogni numero di worker è primo, secondo e ultimo una volta.
    for index in range(repeats):
        start = index % len(workers)
        for count in workers[start:] + workers[:start]:
            yield index + 1, count


def warm_up(ready=None, workers=1):
    # Il pool crea i processi al primo submit. La barriera impedisce a un solo
    # processo già pronto di eseguire anche il riscaldamento dei processi più lenti.
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam([parameter])
    parameter.square().backward()
    optimizer.step()
    if ready is not None:
        # Un file per PID nella directory nuova della prova. Nessun server di
        # sincronizzazione aggiuntivo, nessuna attesa nella finestra cronometrata.
        (ready / str(os.getpid())).touch()
        deadline = perf_counter() + 180
        while len(list(ready.iterdir())) < workers:
            if perf_counter() >= deadline:
                raise TimeoutError("Non tutti i processi hanno terminato il riscaldamento.")
            sleep(.02)


def quiet_execute(*args, **kwargs):
    # Manteniamo i log per run senza inviare migliaia di righe al terminale SSH.
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        return execute(*args, **kwargs)


def measure(root, manifest, candidates, variants, workers):
    """Tempi reali per variante, con un unico pool come nella campagna lunga."""
    root.mkdir(parents=True)
    write_json(root / "campaign.json", manifest)
    start = perf_counter()
    dataset, model = manifest["protocol"]["dataset"], manifest["benchmark_model"]
    graphs = load_dataset(dataset, force_reload=True)
    splits = load_splits(len(graphs), dataset=dataset)
    seed = manifest["protocol"]["selection_seed"]
    jobs = [(candidate, seed) for candidate in candidates]
    times = {}
    # Anche i processi avviati con spawn ricevono la stessa opzione del caso seriale.
    # Ciascuno scrive i propri file senza contendersi il lock di experiments.csv.
    run_one = partial(quiet_execute, defer_registry=True)
    with worker_pool(workers, root, manifest, graphs, splits, run_one) as pool:
        if pool is None:
            warm_up()
        else:
            ready = root / "ready"
            ready.mkdir()
            futures = [pool.submit(warm_up, ready, workers) for _ in range(workers)]
            for future in futures:
                future.result()
        for variant in variants:
            group = (model, variant, 0)
            print(f"  {dataset} {model} {variant} | {workers} worker | {len(jobs)} candidati", flush=True)
            begin = perf_counter()
            if pool is None:
                for candidate, seed in jobs:
                    run_one(root, manifest, graphs, splits[0], group, candidate, seed)
            else:
                for _ in parallel_stage(pool, workers, group, jobs):
                    pass
            times[variant] = perf_counter() - begin
            print(f"  {variant}: {times[variant]:.2f} s", flush=True)
    return perf_counter() - start, times


def results(root, manifest, candidates, variants, workers):
    if read_manifest(root) != manifest:
        raise ValueError(f"Manifest diverso in {root}")
    done = completed_runs(root, manifest)
    spec = manifest["protocol"]
    expected = {(variant, c["candidate"]) for variant in variants for c in candidates}
    records = [row for group in done.values() for row in group.values()]
    if len(records) != len(expected) or any(row["stage"] != "selection" for row in records):
        raise ValueError(f"Numero di run errato in {root}")
    metrics = {}
    for path in root.rglob("metrics.csv"):
        config = json.loads(path.with_name("config.json").read_text())
        key = config["variants"][0], config["candidate"]
        if (key in metrics or config["workers"] != workers or config["fold"] != 0
                or config["seed"] != spec["selection_seed"] or manifest["benchmark_model"] not in config["models"]):
            raise ValueError(f"Configurazione incoerente in {path}")
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != spec["epochs"]:
            raise ValueError(f"Numero di epoche errato in {path}")
        for row in rows:
            del row["seconds"]
        metrics[key] = rows, path.with_name("best.pt")
    if metrics.keys() != expected:
        raise ValueError(f"Candidati o varianti inattesi in {root}")
    return metrics, max(row["process_peak_ram_mib"] for row in records)


def compare(reference, measured):
    if reference.keys() != measured.keys():
        raise ValueError("Insiemi di candidati diversi fra le prove.")
    for candidate, (epochs, path) in measured.items():
        expected, other = reference[candidate]
        if epochs != expected:
            raise ValueError(f"Metriche diverse per il candidato {candidate}")
        actual_state = torch.load(path, weights_only=True)
        reference_state = torch.load(other, weights_only=True)
        if actual_state.pop("operators") != reference_state.pop("operators"):
            raise ValueError(f"Operatori diversi per il candidato {candidate}")
        torch.testing.assert_close(actual_state, reference_state, rtol=0, atol=0)


def summarize(timings, variants):
    """La campagna esegue entrambe le varianti con gli stessi worker."""
    by_workers = defaultdict(list)
    for row in timings:
        by_workers[row["workers"]].append(row)
    summary = []
    for workers, rows in by_workers.items():
        totals = [sum(row["variant_seconds"].values()) for row in rows]
        summary.append(dict(workers=workers, median_seconds=median(totals),
                            min_seconds=min(totals), max_seconds=max(totals),
                            variant_medians={v: median(row["variant_seconds"][v] for row in rows)
                                             for v in variants},
                            process_peak_ram_mib=max(r["process_peak_ram_mib"] for r in rows)))
    return sorted(summary, key=lambda r: (r["median_seconds"], r["workers"]))


def run_trials(root, manifest, candidates, variants, trials):
    # Si riprendono solo prove intere. Mescolare i tempi di due avvii altererebbe il confronto.
    saved = root / "timings.json"
    timings = json.loads(saved.read_text()) if saved.exists() else []
    if len(timings) > len(trials):
        raise ValueError("Troppe prove nel riepilogo.")
    reference = None
    for index, (repeat, workers) in enumerate(trials):
        print(f"Prova {index+1}/{len(trials)} | giro {repeat} | worker {workers}", flush=True)
        new_trial = index == len(timings)
        if not new_trial:
            row = timings[index]
            folder = root / row["folder"]
            if (row["repeat"], row["workers"]) != (repeat, workers):
                raise ValueError("Ordine delle prove incoerente nel riepilogo.")
        else:
            folder = root / f"{index}-workers-{workers}-{datetime.now():%H%M%S-%f}"
            # A pool chiuso e cronometri fermi basta una scansione della sola
            # prova. I riepiloghi restano consultabili anche dopo un Ctrl+C.
            try:
                elapsed, times = measure(folder, manifest, candidates, variants, workers)
            finally:
                if folder.is_dir():
                    rebuild_registry(folder)
        current, peak = results(folder, manifest, candidates, variants, workers)
        if reference is None:
            reference = current
        else:
            compare(reference, current)
        if new_trial:
            timings.append(dict(workers=workers, repeat=repeat, folder=folder.name,
                                seconds=elapsed, variant_seconds=times, process_peak_ram_mib=peak,
                                speedup=timings[0]["seconds"] / elapsed if timings else 1.0))
            write_json(saved, timings)
        print("  Verificato", folder.name, flush=True)
    return summarize(timings, variants)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    manifest = new_manifest(torch.device("cpu"), args.threads, args.operators, dataset=args.dataset)
    manifest["benchmark_model"] = args.model
    spec = manifest["protocol"]
    spec["epochs"] = args.epochs
    # A lavoro fisso l'early stopping non deve troncare un singolo candidato.
    spec["patience"] = max(spec["patience"], args.epochs)
    del manifest["campaign_id"]
    manifest["campaign_id"] = fingerprint(manifest)
    candidates = sample_candidates(spec, args.candidates, args.model)
    variants = list(VARIANTS) if args.variant == "both" else [args.variant]
    plan = dict(dataset=args.dataset, model=args.model, operators=args.operators, threads=args.threads, epochs=args.epochs,
                variants=variants, workers=args.workers, repeats=args.repeats,
                candidates=[c["candidate"] for c in candidates], fold=0, seed=spec["selection_seed"],
                registry="local_after_trial", campaign_id=manifest["campaign_id"],
                benchmark_sha256=digest(Path(__file__)))
    root = args.resume or args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.resume:
        if json.loads((root / "plan.json").read_text()) != plan:
            raise ValueError("Piano diverso. Riprendi con gli stessi argomenti, codice e ambiente.")
    else:
        root.mkdir(parents=True)
        write_json(root / "plan.json", plan)
    print("Benchmark", root, flush=True)
    trials = list(schedule(args.workers, args.repeats))
    with (root / ".benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Benchmark già attivo nella stessa directory.")
        ranking = run_trials(root, manifest, candidates, variants, trials)
        write_json(root / "ranking.json", ranking)
    print("\nClassifica a processi pronti (secondi)")
    for r in ranking:
        detail = " | ".join(f"{k} {v:.2f}" for k, v in r["variant_medians"].items())
        print(f'{r["workers"]:2} worker | {detail} | mediana totale {r["median_seconds"]:.2f} '
              f'| min {r["min_seconds"]:.2f} | max {r["max_seconds"]:.2f}')
    print(f'Più veloce nella prova: --workers {ranking[0]["workers"]} --threads {args.threads}')
    print("Riepilogo", root / "ranking.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
