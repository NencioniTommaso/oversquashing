"""Log del singolo training e indice dei run per una directory di risultati."""

import argparse
import csv
import fcntl
import json
import logging
import os
import platform
import resource
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch_geometric


logger = logging.getLogger("oversquashing")


def write_json(path, data):
    # Il registro deve poter leggere solo file completi anche durante il training.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def environment(device):
    """Informazioni visibili al processo Linux/WSL. Git è facoltativo."""
    cpu = platform.processor()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    info = {
        "python": platform.python_version(), "system": platform.platform(),
        "torch": torch.__version__, "pyg": torch_geometric.__version__, "numpy": np.__version__,
        "device": str(device), "threads": torch.get_num_threads(),
        "cpu": cpu, "logical_cpus": os.cpu_count(),
        "ram_mib": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**2,
        "git_commit": None, "git_dirty": None,
    }
    if device.type == "cuda":
        info.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    vram_mib=torch.cuda.get_device_properties(device).total_memory / 1024**2)

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, text=True,
            stderr=subprocess.DEVNULL, timeout=5,
        ).strip()

    try:
        info["git_commit"] = git("rev-parse", "HEAD")
        info["git_dirty"] = bool(git("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        logger.warning("Informazioni Git incomplete. Proseguo senza i campi mancanti.")
    return info


@contextmanager
def log_handlers(run_dir, label=""):
    """Condividi il logger fra train e training solo per la durata del run."""
    terminal = logging.StreamHandler(sys.stdout)
    terminal.setLevel(logging.INFO)
    file = logging.FileHandler(run_dir / "experiment.log", mode="x", encoding="utf-8")
    file.setLevel(logging.DEBUG)
    prefix = "%(asctime)s | %(levelname)s | "
    terminal.setFormatter(logging.Formatter(prefix + label + "%(message)s"))
    file.setFormatter(logging.Formatter(prefix + "%(message)s"))
    previous = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in (terminal, file):
        logger.addHandler(handler)
    try:
        yield
    finally:
        # Senza rimozione il run successivo scriverebbe anche nel file precedente.
        for handler in (terminal, file):
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous[0])
        logger.propagate = previous[1]


COLUMNS = [
    "run_dir", "status", "dataset", "model", "variant", "fold", "seed", "shuffle_eval",
    "device", "parameters", "started_at", "finished_at", "epochs_run", "early_stopped",
    "best_epoch", "val_loss", "val_acc", "total_seconds", "process_peak_ram_mib",
    "peak_gpu_mib", "git_commit", "git_dirty", "error",
    "campaign_id", "stage", "candidate", "monitor", "train_acc", "test_loss", "test_acc",
    "workers", "threads", "pid", "operators",
]


def registry_row(path, root):
    """I vecchi pilot hanno solo le metriche in summary.json."""
    relative = str(path.parent.relative_to(root))
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            raise ValueError("Il riepilogo deve essere un oggetto JSON")
        if "status" not in row:
            if not {"best_epoch", "val_loss", "val_acc"} <= row.keys():
                raise ValueError("Metriche del vecchio pilot incomplete")
            old = json.loads((path.parent / "config.json").read_text())
            model, = old["models"]
            variant, = old["variants"]
            row.update(status="COMPLETED", dataset=old["dataset"], fold=old["fold"],
                       seed=old["seed"], model=model, variant=variant, device=old["resolved_device"],
                       shuffle_eval=old.get("shuffle_eval", False))
        row.setdefault("operators", "modern")
        return dict(row, run_dir=relative)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Un vecchio file danneggiato non deve bloccare nuovi esperimenti.
        logger.warning("Riepilogo illeggibile %s | %s", path, exc)
        return {"run_dir": relative, "status": "UNREADABLE", "error": str(exc)}


def rebuild_registry(root):
    """Una riga per directory contenente un riepilogo, anche per i pilot precedenti."""
    index = root / "experiments.csv"
    # Due processi nella stessa directory devono pubblicare l'indice uno alla volta.
    with (root / ".experiments.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        temp = index.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for path in sorted(root.glob("**/fold-*/seed-*/*/summary.json")):
                writer.writerow(registry_row(path, root))
        temp.replace(index)
    return index


def update_registries(root):
    """Un indice locale per la campagna e uno trasversale alle campagne del progetto."""
    rebuild_registry(root)
    results = Path("results").resolve()
    if results in root.resolve().parents:
        rebuild_registry(results)


@contextmanager
def campaign_registries(root, interval=60):
    """Un solo thread nel coordinatore aggiorna i CSV anche durante training lunghi."""
    stop = threading.Event()

    def refresh():
        try:
            update_registries(root)
        except OSError as exc:
            # Il CSV è rigenerabile dai summary.json. Un errore dell'indice
            # non deve interrompere il training o nascondere un errore del run.
            print(f"Impossibile aggiornare i registri di {root} | {exc}", file=sys.stderr, flush=True)

    def periodic_refresh():
        # wait consente di interrompere l'attesa appena si chiude la campagna.
        while not stop.wait(interval):
            refresh()

    thread = threading.Thread(target=periodic_refresh, name="campaign-registries")
    thread.start()
    try:
        yield
    finally:
        # Il pool si è già chiuso. Attendiamo un'eventuale scansione in corso
        # prima di pubblicare anche gli ultimi esiti, inclusi errori e Ctrl+C.
        stop.set()
        thread.join()
        refresh()


@contextmanager
def experiment(config, name, variant, *, defer_registry=False):
    """Salva sempre il singolo run. Con defer_registry il chiamante ricrea l'indice CSV."""
    root = Path(config["output_dir"])
    start = datetime.now().astimezone()
    tag = start.strftime("%Y%m%d-%H%M%S-%f")
    label = ""
    if "campaign_id" in config:
        # I candidati di selezione condividono fold e seed. Includiamo anche
        # l'ID del candidato e il processo per evitare collisioni fra tentativi.
        tag += f"-c{config['candidate']}-p{os.getpid()}"
        if config.get("workers", 1) > 1:
            label = (f"[{name}/{variant} f{config['fold']} c{config['candidate']} "
                     f"s{config['seed']} pid={os.getpid()}] ")
    run_dir = (root / config["dataset"] / name / variant / f"fold-{config['fold']}"
               / f"seed-{config['seed']}" / tag)
    run_dir.mkdir(parents=True)
    summary = {
        "status": "RUNNING", "started_at": start.isoformat(), "dataset": config["dataset"],
        "model": name, "variant": variant, "fold": config["fold"], "seed": config["seed"],
        "shuffle_eval": config["shuffle_eval"],
        "device": config["device"], "operators": config.get("operators", "modern"),
        "workers": config.get("workers", 1), "threads": torch.get_num_threads(), "pid": os.getpid(),
    }
    if "campaign_id" in config:
        for key in ("campaign_id", "stage", "candidate", "monitor"):
            summary[key] = config[key]
    with log_handlers(run_dir, label):
        timer = perf_counter()
        logger.info("RUNNING | %s | operatori %s", run_dir, summary["operators"])
        try:
            write_json(run_dir / "summary.json", summary)
            if not defer_registry:
                update_registries(root)
            yield run_dir, summary
            summary["status"] = "COMPLETED"
        except KeyboardInterrupt:
            summary["status"] = "INTERRUPTED"
            logger.warning("Interruzione del run", exc_info=True)
            raise
        except Exception as exc:
            summary.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            logger.exception("Errore nel run")
            raise
        finally:
            # ru_maxrss è in KiB su Linux e comprende i run precedenti del processo.
            summary["process_peak_ram_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            summary["total_seconds"] = perf_counter() - timer
            summary["finished_at"] = datetime.now().astimezone().isoformat()
            write_json(run_dir / "summary.json", summary)
            logger.info("%s | %.3f s | picco RAM processo %.1f MiB",
                        summary["status"], summary["total_seconds"], summary["process_peak_ram_mib"])
            if not defer_registry:
                update_registries(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rigenera experiments.csv dai riepiloghi dei run.")
    parser.add_argument("output_dir", type=Path)
    print(rebuild_registry(parser.parse_args().output_dir))
