"""Identità della campagna e controlli dei singoli run prima di resume e riepilogo."""

import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
import torch_geometric

from protocol import MODELS, OPERATORS, VARIANTS, digest, protocol, run_config, verified_files, winner


def fingerprint(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def new_manifest(device, threads, operators="modern", *, dataset="ENZYMES"):
    if operators not in OPERATORS:
        raise ValueError(f"Operatori sconosciuti: {operators}")
    # Il commit da solo non distingue due versioni con modifiche locali.
    source = Path(__file__).parent
    modules = ["dataset.py", "data_split.py", "training.py", "train.py", "protocol.py",
               "models/gin.py", "models/graphsage.py", "models/fa.py", "models/__init__.py",
               "models/pyg142.py",
               "campaign.py", "campaign_store.py", "experiment_log.py", "parallel_runs.py"]
    spec = protocol(dataset)
    manifest = {
        "operators": operators, "protocol": spec, "device": str(device), "threads": threads,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "pyg": torch_geometric.__version__},
        "sources": {name: digest(source / name) for name in modules},
        "data": verified_files(spec),
    }
    return dict(manifest, campaign_id=fingerprint(manifest))


def read_manifest(root):
    path = root / "campaign.json"
    if not path.is_file():
        raise ValueError(f"Nessuna campagna in {root}. Verifica --output-dir.")
    data = json.loads(path.read_text())
    saved = data.pop("campaign_id")
    if fingerprint(data) != saved:
        raise ValueError("Manifest della campagna modificato.")
    if data.get("operators", "modern") not in OPERATORS:
        raise ValueError("Operatori sconosciuti nel manifest.")
    return dict(data, campaign_id=saved)


def compatible_enzymes_file(name, before, after):
    """Solo le coppie esatte verificate nell'estensione a NCI1."""
    if before == after:
        return True
    path = Path(__file__).parent / "configs/enzymes_extension.json"
    return [before, after] == json.loads(path.read_text()).get(name)


def compatible_sources(saved, current):
    """Nessuna transizione tra dataset o semantiche degli operatori."""
    operators = saved.get("operators", "modern")
    dataset = saved["protocol"]["dataset"]
    if operators != current.get("operators", "modern") or dataset != current["protocol"]["dataset"]:
        return False
    if saved["sources"] == current["sources"]:
        return True
    pair = [fingerprint(m["sources"]) for m in (saved, current)]
    # Revisioni verificate in ordine cronologico: registro per run, rinvio
    # nel benchmark, aggiornamento periodico in campagna. Si può solo avanzare.
    config = Path(__file__).parent / "configs/registry_compatibility.json"
    revisions = json.loads(config.read_text())
    if pair[1] in revisions:
        if pair[0] in revisions[:revisions.index(pair[1])]:
            return True
        # La prima revisione è quella già verificata sugli archivi ENZYMES.
        pair[1] = revisions[0]
    if dataset != "ENZYMES":
        return False
    if compatible_enzymes_file("campaign", *pair):
        return True
    if operators != "modern":
        return False
    approved = json.loads((Path(__file__).parent / "configs/resume_compatibility.json").read_text())
    return pair in approved or any(a == pair[0] and compatible_enzymes_file("campaign", b, pair[1])
                                   for a, b in approved)


def resume_manifest(root, current):
    """Conserva l'ID iniziale solo per transizioni esplicitamente verificate."""
    saved = read_manifest(root)
    if saved == current:
        return saved
    # Nei manifest precedenti esisteva solo il calcolo moderno. Conserviamo
    # l'ID e le impronte del run iniziale e verifichiamo il resto senza eccezioni.
    expected = dict(saved, sources=current["sources"], campaign_id=current["campaign_id"])
    expected.setdefault("operators", "modern")
    if expected != current or not compatible_sources(saved, current):
        raise SystemExit("Campagna incompatibile. Controlla operatori, codice, ambiente, dati, device e thread.")
    print("Ripresa di una revisione verificata. Registro i nuovi sorgenti nei run.")
    return dict(saved, execution_sources=current["sources"])


def artifact_hashes(folder):
    return {f: digest(folder / f) for f in ("config.json", "metrics.csv", "best.pt")}


def check_completed(root, folder, manifest, row):
    """Verifica l'identità del lavoro, anche quando due candidati usano lo stesso seed."""
    spec = manifest["protocol"]
    group = row["model"], row["variant"], row["fold"]
    model, variant, fold = group
    if model not in MODELS or variant not in VARIANTS or fold not in range(spec["folds"]):
        raise ValueError(f"Gruppo sconosciuto in {folder}")
    number, seed = row["candidate"], row["seed"]
    if not 1 <= number <= len(spec[model]) or seed not in [spec["selection_seed"], *spec["final_seeds"]]:
        raise ValueError(f"Configurazione o seed sconosciuti in {folder}")
    candidate = spec[model][number - 1]
    expected = run_config(manifest, root, group, candidate, seed)
    config = json.loads((folder / "config.json").read_text())
    # Solo i vecchi manifest ammettono file privi della voce operators.
    fallback = "modern" if "operators" not in manifest else None
    if fallback:
        config.setdefault("operators", fallback)
    if row.get("operators", fallback) != expected["operators"]:
        raise ValueError(f"Operatori incoerenti nel riepilogo di {folder}")
    for key, value in expected.items():
        if key != "output_dir" and config.get(key) != value:
            raise ValueError(f"{key} incoerente in {folder}")
    for key in ("stage", "dataset", "monitor", "device", "shuffle_eval"):
        if row[key] != expected[key]:
            raise ValueError(f"{key} incoerente nel riepilogo di {folder}")
    if config["split_sha256"] != manifest["data"][f"splits/{spec['dataset']}_splits.json"]:
        raise ValueError(f"Split diverso in {folder}")
    if not 1 <= row["best_epoch"] <= row["epochs_run"] <= spec["epochs"]:
        raise ValueError(f"Epoca non valida in {folder}")
    if row["stage"] == "selection" and ("test_loss" in row or "test_acc" in row):
        raise ValueError(f"Test presente in selezione in {folder}")
    for phase in (["train", "val", "test"] if row["stage"] == "assessment" else ["train", "val"]):
        if not 0 <= row[phase + "_acc"] <= 1 or not math.isfinite(row[phase + "_loss"]):
            raise ValueError(f"Metrica non valida in {folder}")
    if row["artifacts"] != artifact_hashes(folder):
        raise ValueError(f"File del run mancanti o modificati in {folder}")
    with (folder / "metrics.csv").open(newline="") as file:
        epochs = list(csv.DictReader(file))
    if len(epochs) != row["epochs_run"]:
        raise ValueError(f"Metriche incomplete in {folder}")
    criterion = candidate["monitor"]
    direction = 1 if criterion == "val_acc" else -1
    expected_best = max(epochs, key=lambda e: (direction * float(e[criterion]), int(e["epoch"])))
    if int(expected_best["epoch"]) != row["best_epoch"]:
        raise ValueError(f"Epoca scelta incoerente con {criterion} in {folder}")
    selected = epochs[row["best_epoch"] - 1]
    if any(float(selected[key]) != row[key] for key in ("train_acc", "val_loss", "val_acc")):
        raise ValueError(f"Metriche di selezione incoerenti in {folder}")
    if row["stage"] == "assessment":
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if best.get("operators", fallback) != expected["operators"]:
            raise ValueError(f"Operatori incoerenti nel checkpoint di {folder}")
        if best["epoch"] != row["best_epoch"] or any(
            row[key] != best[key] for key in ("val_loss", "val_acc", "test_loss", "test_acc")
        ):
            raise ValueError(f"Metriche diverse dal checkpoint in {folder}")
    return group


def completed_runs(root, manifest):
    # Le chiavi sono (modello, variante, fold). Il CSV è un indice rigenerabile.
    done = {}
    for path in root.glob("**/fold-*/seed-*/*/summary.json"):
        row = json.loads(path.read_text())
        if row.get("campaign_id") != manifest["campaign_id"]:
            raise ValueError(f"Run estraneo alla campagna in {path}")
        if row["status"] in ("INTERRUPTED", "FAILED", "RUNNING"):
            continue
        if row["status"] != "COMPLETED":
            raise ValueError(f"Stato inatteso in {path}")
        group = check_completed(root, path.parent, manifest, row)
        key = row["candidate"], row["seed"]
        records = done.setdefault(group, {})
        if key in records:
            raise ValueError(f"Run completato duplicato per {group} {key}")
        records[key] = row
    for group, records in done.items():
        selected_candidate(manifest["protocol"], group, records)
    return done


def selected_candidate(spec, group, records):
    """Senza l'intera griglia non può esistere alcun risultato di assessment."""
    selection = [r for r in records.values() if r["stage"] == "selection"]
    finals = [r for r in records.values() if r["stage"] == "assessment"]
    if len(selection) != len(spec[group[0]]):
        if finals:
            raise ValueError(f"Assessment con selezione incompleta per {group}")
        return None
    best = winner(selection)
    if any(r["candidate"] != best["candidate"] for r in finals):
        raise ValueError(f"Assessment con un candidato diverso dal vincitore per {group}")
    return best
