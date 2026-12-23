"""Confronto CPU a lavoro fisso. Solo selezione su ENZYMES, mai test."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from protocol import OPERATORS
from campaign import launch
from campaign_store import completed_runs, fingerprint, new_manifest
from experiment_log import write_json


def results(root, manifest):
    records = completed_runs(root, manifest)[("gin", "base", 0)]
    metrics = {}
    for path in root.rglob("metrics.csv"):
        # La directory è nuova e contiene un solo run per candidato.
        candidate = json.loads(path.with_name("config.json").read_text())["candidate"]
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            del row["seconds"]
        metrics[candidate] = rows, path.with_name("best.pt")
    if len(records) != len(metrics) or len(metrics) != 24:
        raise ValueError("Mancano risultati nella prova.")
    return metrics


def compare(reference, measured):
    for candidate, (epochs, path) in measured.items():
        expected, other = reference[candidate]
        if epochs != expected:
            raise ValueError(f"Metriche diverse per il candidato {candidate}")
        actual_state = torch.load(path, weights_only=True)
        reference_state = torch.load(other, weights_only=True)
        if actual_state.pop("operators") != reference_state.pop("operators"):
            raise ValueError(f"Operatori diversi per il candidato {candidate}")
        torch.testing.assert_close(actual_state, reference_state, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 6, 8, 12])
    parser.add_argument("--operators", choices=OPERATORS, default="modern")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if min(*args.workers, args.threads, args.epochs) <= 0 or args.workers[0] != 1:
        parser.error("Usa valori positivi e inizia con il riferimento sequenziale (1).")
    # Manifest separato. Queste prove tecniche non entrano nella campagna lunga.
    manifest = new_manifest(torch.device("cpu"), args.threads, args.operators)
    manifest["protocol"]["epochs"] = args.epochs
    del manifest["campaign_id"]
    manifest["campaign_id"] = fingerprint(manifest)
    root = Path("results/parallel-benchmark") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    workers = args.workers
    args.selection_only, args.max_runs = True, 24
    reference = None
    timings = []
    for index, count in enumerate(workers):
        args.workers = count
        args.output_dir = root / f"{index}-workers-{count}"
        args.output_dir.mkdir(parents=True)
        write_json(args.output_dir / "campaign.json", manifest)
        start = perf_counter()
        launch(args, manifest, [("gin", "base", 0)], {})
        elapsed = perf_counter() - start
        current = results(args.output_dir, manifest)
        if reference is None:
            reference = current
        else:
            compare(reference, current)
        timings.append({"workers": count, "seconds": elapsed, "speedup": timings[0]["seconds"] / elapsed
                        if timings else 1.0})
        write_json(root / "timings.json", timings)
        print("Verificato", args.output_dir, timings[-1], flush=True)


if __name__ == "__main__":
    main()
