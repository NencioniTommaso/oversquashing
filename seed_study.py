"""GraphSAGE +FA pyg142, fold 9. Incrocia pesi iniziali e sequenze di batch senza test."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import resource
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from ablation import read_study, restore, save_state
from campaign_store import fingerprint as manifest_hash, new_manifest
from dataset import BenchmarkSampler, load_enzymes, load_splits, make_loaders
from diagnose_gradients import Trace, write_rows
from experiment_log import environment, write_json
from parallel_runs import parallel_stage, worker_pool
from protocol import digest
from train import build_model, resolve_device
from training import evaluate, train_epoch

CPU = torch.device("cpu")
SEEDS = (11, 12, 13)
FOLD, CANDIDATE = 9, 55
OUTPUT = Path("results/graphsage-fa-seed-study")
ARTIFACTS = ("best.pt", "resume.pt", "epochs.csv", "steps.csv")


def new_model(config, device=CPU):
    model, optimizer, _ = build_model("graphsage", "fa", config["params"], device, operators="pyg142")
    return model, optimizer


def reference(seed, config, split, epochs, *, skip_validation=False):
    """Ricostruisce le estrazioni della selezione, inclusi i passaggi in validation."""
    torch.manual_seed(seed)
    model, _ = new_model(config)
    # I valori restituiti dal loader sono le posizioni locali, non gli ID di ENZYMES.
    # Il forward del nostro GraphSAGE non estrae numeri casuali.
    positions = [range(len(ids)) for ids in split[:2]]
    indices = range(max(map(len, positions)))
    train, val = make_loaders(indices, positions, config["batch_size"], benchmark=True)
    orders = []
    for _ in range(epochs):
        # Iterare il vero loader riproduce anche il consumo del suo seed interno.
        order = torch.cat(list(train))
        val_order = None if skip_validation else torch.cat(list(val))
        orders.append((order, val_order))
    return deepcopy(model.state_dict()), orders


class FixedSampler(BenchmarkSampler):
    """Conserva il calcolo delle percentuali per batch previsto da training._run_epoch."""

    def __init__(self, order):
        super().__init__(len(order))
        if not torch.equal(order.sort().values, torch.arange(self.size)):
            raise ValueError("Permutazione incompleta o con duplicati.")
        self.order = order

    def __iter__(self):
        return iter(self.order.tolist())


def loader(graphs, order, batch_size):
    # Il sampler legge indici già fissati. Il generatore del loader serve al seed interno.
    return DataLoader(graphs, batch_size=batch_size, sampler=FixedSampler(order),
                      generator=torch.Generator().manual_seed(0))


def fingerprint(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare(device, epochs, split):
    """Il padre genera i tre stati e le sequenze una volta, prima di avviare i processi."""
    manifest = new_manifest(device, 1, "pyg142")
    spec = manifest["protocol"]
    config = spec["graphsage"][CANDIDATE - 1]
    if (config["candidate"] != CANDIDATE or config["monitor"] != "val_acc"
            or config["params"]["aggregation"] != "add"):
        raise ValueError("Griglia diversa da quella del candidato 55.")
    weights, orders = {}, {}
    for seed in SEEDS:
        weights[seed], pairs = reference(seed, config, split, epochs)
        orders[seed] = torch.stack([train for train, _ in pairs])
        if seed == 11:
            validation = torch.stack([val for _, val in pairs])
    # Le chiavi sono stringhe anche in memoria per consentire il confronto dopo il JSON.
    initial_hashes = {str(i): fingerprint(weights[i].values()) for i in SEEDS}
    order_hashes = {str(j): fingerprint([orders[j]]) for j in SEEDS}
    if len(set(initial_hashes.values())) != 3 or len(set(order_hashes.values())) != 3:
        raise ValueError("Servono tre stati e tre sequenze distinti.")
    env = environment(device)
    scripts = [Path(__file__).with_name(name) for name in
               ("seed_study.py", "ablation.py", "diagnose_gradients.py")]
    study = dict(model="graphsage", variant="fa", fold=FOLD, config=config, campaign=manifest,
                 seeds=list(SEEDS), validation_seed=11, epochs=epochs, patience=spec["patience"],
                 horizon=min(500, epochs), probe_indices=list(split[0][:config["batch_size"]]),
                 initial_hashes=initial_hashes, order_hashes=order_hashes,
                 validation_hash=fingerprint([validation]), optimizer="Adam", weight_decay=0,
                 device=str(device), threads=1, cpu=env["cpu"], gpu=env.get("gpu"),
                 scripts={p.name: digest(p) for p in scripts},
                 flags={k: os.getenv(k) for k in ("ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS",
                                                  "MKL_CBWR", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                  "OPENBLAS_NUM_THREADS")})
    controls = dict(initial=weights, train=orders, val=validation)
    return dict(study, study_id=manifest_hash(study)), controls


def location(root, i, j):
    return root / f"init-{i}" / f"order-{j}"


@torch.no_grad()
def probe_silent(model, probe):
    """Sonda fissa a fine epoca. L'ingresso di fc2 è il vettore dopo la ReLU."""
    counts = []

    def observe(layer, inputs):
        counts.append(int((inputs[0] == 0).all(dim=1).sum()))

    with model.fc2.register_forward_pre_hook(observe):
        model.eval()
        model(probe)
    return 100 * counts[0] / probe.num_graphs


def fit(folder, study, record, model, opt, job, train, val, stopping):
    start = perf_counter()
    device = torch.device(study["device"])
    size = study["config"]["batch_size"]
    probe = Batch.from_data_list(train[:size]).to(device)
    key = (study["study_id"], record["init"], record["order"])
    trace = Trace(model)
    trace.attach(opt)
    try:
        with (folder / "steps.csv").open("a+") as steps, (folder / "epochs.csv").open("a+") as metrics:
            files = (steps, metrics)
            epoch, best, elapsed = restore(folder, key, model, opt, files)
            while epoch < study["epochs"] and (best is None or epoch - best["epoch"] < study["patience"]):
                if stopping():
                    raise KeyboardInterrupt
                # Il checkpoint conta epoche concluse. La riga successiva parte da indice epoch.
                order, val_order = job["train"][epoch], job["val"][epoch]
                epoch += 1
                trace.rows.clear()
                loss, acc = train_epoch(model, loader(train, order, size), opt, device)
                vloss, vacc = evaluate(model, loader(val, val_order, size), device)
                scores = dict(epoch=epoch, train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc)
                if best is None or vacc >= best["val_acc"]:
                    best = deepcopy(dict(**scores, key=key, model=model.state_dict(),
                                         optimizer=opt.state_dict(), operators="pyg142"))
                write_rows(steps, [dict(epoch=epoch, batch=k, **r) for k, r in enumerate(trace.rows, 1)])
                if sum(r["n"] for r in trace.rows) != len(train):
                    raise ValueError("Traccia di training incompleta.")
                grads = [r["grad"] for r in trace.rows]
                row = dict(**scores, train_order=fingerprint([order]), val_order=fingerprint([val_order]),
                           silent_pct=100 * sum(r["silent"] for r in trace.rows) / len(train),
                           probe_silent_pct=probe_silent(model, probe), median_grad=median(grads),
                           max_grad=max(grads), zero_body=sum(r["grad_body"] == 0 for r in trace.rows))
                write_rows(metrics, [row])
                if epoch % 10 == 0 or epoch == study["epochs"] or epoch - best["epoch"] >= study["patience"]:
                    seconds = elapsed + perf_counter() - start
                    save_state(folder / "resume.pt", dict(
                        key=key, epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                        best=best, offsets=[f.tell() for f in files], elapsed=seconds,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
                    record.update(epoch=epoch, seconds=seconds, best_epoch=best["epoch"],
                                  best_val_acc=best["val_acc"], train_acc=acc)
                    write_json(folder / "run.json", record)
            # Gestisce anche una ripresa dopo l'ultimo checkpoint e prima del riepilogo.
            save_state(folder / "best.pt", best)
            record.update(epoch=epoch, best_epoch=best["epoch"], best_val_acc=best["val_acc"],
                          seconds=elapsed + perf_counter() - start)
    finally:
        trace.close()


def execute(root, study, graphs, split, group, job, seed, *, workers, stopping):
    i, j = job["candidate"], seed
    folder = location(root, i, j)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(study["device"])
    # Come per i grafi, nella coda viaggiano solo gli identificativi.
    # La lettura non richiede la condivisione di descrittori fra processi.
    controls = torch.load(root / "controls.pt", map_location="cpu", weights_only=True)
    job = dict(initial=controls["initial"][i], train=controls["train"][j], val=controls["val"])
    torch.manual_seed(i)
    model, opt = new_model(study["config"], device)
    model.load_state_dict(job["initial"])
    initial = fingerprint(t.cpu() for t in model.state_dict().values())
    if (initial != study["initial_hashes"][str(i)] or
            fingerprint([job["train"]]) != study["order_hashes"][str(j)] or
            fingerprint([job["val"]]) != study["validation_hash"]):
        raise ValueError("Pesi o sequenze inattesi.")
    train, val = ([graphs[k] for k in ids] for ids in split[:2])
    record = dict(study_id=study["study_id"], init=i, order=j, initialization=initial,
                  workers=workers, environment=environment(device), status="RUNNING")
    path = folder / "run.json"
    write_json(path, record)
    try:
        fit(folder, study, record, model, opt, job, train, val, stopping)
        record["files"] = {name: digest(folder / name) for name in ARTIFACTS}
        record["status"] = "COMPLETED"
    except BaseException as exc:
        record.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                      error=repr(exc))
        raise
    finally:
        record["peak_ram_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        write_json(path, record)
    return (f"Pesi {i}, ordine {j} | {record['epoch']} epoche | validation {record['best_val_acc']:.2%}"
            f" | {record['seconds']:.1f} s | {record['peak_ram_mib']:.0f} MiB")


def completed(root, study, i, j):
    folder = location(root, i, j)
    path = folder / "run.json"
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    if (r["study_id"], r["init"], r["order"]) != (study["study_id"], i, j):
        raise ValueError(f"Identità inattesa in {folder}.")
    if r["status"] != "COMPLETED":
        return False
    if r["initialization"] != study["initial_hashes"][str(i)]:
        raise ValueError(f"Pesi iniziali errati in {folder}.")
    for name in ARTIFACTS:
        if digest(folder / name) != r["files"][name]:
            raise ValueError(f"File alterato in {folder / name}.")
    return True


def effects(rows, metric):
    values = {(r["init"], r["order"]): r[metric] for r in rows}
    overall = mean(values.values())
    by_init = {i: mean(values[i, j] for j in SEEDS) for i in SEEDS}
    by_order = {j: mean(values[i, j] for i in SEEDS) for j in SEEDS}
    interaction = {i: {j: values[i, j] - by_init[i] - by_order[j] + overall for j in SEEDS}
                   for i in SEEDS}
    return dict(mean=overall, by_init=by_init, by_order=by_order, interaction_pp=interaction)


def summarize(root, study):
    controls = torch.load(root / "controls.pt", map_location="cpu", weights_only=True)
    if fingerprint([controls["val"]]) != study["validation_hash"]:
        raise ValueError("Sequenza di validation alterata.")
    for seed in SEEDS:
        if (fingerprint(controls["initial"][seed].values()) != study["initial_hashes"][str(seed)] or
                fingerprint([controls["train"][seed]]) != study["order_hashes"][str(seed)]):
            raise ValueError(f"Controlli alterati per il seed {seed}.")
    rows = []
    for i, j in product(SEEDS, repeat=2):
        folder = location(root, i, j)
        if not completed(root, study, i, j):
            raise ValueError(f"Training incompleto in {folder}.")
        with (folder / "epochs.csv").open() as stream:
            epochs = list(csv.DictReader(stream))
        for e, row in enumerate(epochs, 1):
            if int(row["epoch"]) != e:
                raise ValueError(f"Epoca mancante in {folder}.")
            # Anche con arresti diversi, ogni cella deve seguire il prefisso assegnato.
            if (row["train_order"] != fingerprint([controls["train"][j][e-1]]) or
                    row["val_order"] != fingerprint([controls["val"][e-1]])):
                raise ValueError(f"Ordine incoerente in {folder}, epoca {e}.")
        best = max(epochs, key=lambda x: (float(x["val_acc"]), int(x["epoch"])))
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if (checkpoint["key"] != (study["study_id"], i, j) or checkpoint["epoch"] != int(best["epoch"])
                or any(checkpoint[k] != float(best[k]) for k in ("train_loss", "train_acc", "val_loss", "val_acc"))):
            raise ValueError(f"Checkpoint incoerente in {folder}.")
        if len(epochs) != min(study["epochs"], int(best["epoch"]) + study["patience"]):
            raise ValueError(f"Early stopping incoerente in {folder}.")
        window = epochs[:study["horizon"]]
        if len(window) != study["horizon"]:
            raise ValueError("Orizzonte di confronto incompleto.")
        rows.append(dict(init=i, order=j, epochs=len(epochs), best_epoch=int(best["epoch"]),
                         val_pct=100 * float(best["val_acc"]), horizon=len(window),
                         peak_common_pct=100 * max(float(r["train_acc"]) for r in window),
                         peak_all_pct=100 * max(float(r["train_acc"]) for r in epochs),
                         max_grad_common=max(float(r["max_grad"]) for r in window),
                         silent_common_pct=mean(float(r["silent_pct"]) for r in window),
                         probe_common_pct=mean(float(r["probe_silent_pct"]) for r in window)))
    temp = root / "summary.csv.tmp"
    with temp.open("w") as stream:
        write_rows(stream, rows)
    temp.replace(root / "summary.csv")
    result = dict(study_id=study["study_id"], rows=rows,
                  peak_common_pct=effects(rows, "peak_common_pct"), val_pct=effects(rows, "val_pct"))
    write_json(root / "summary.json", result)
    return result


def display(summary):
    h = summary["rows"][0]["horizon"]
    for field, title in (("peak_common_pct", f"Picco train nelle prime {h} epoche"),
                         ("val_pct", "Validation al checkpoint")):
        print(f"\n{title} (%)")
        print("Pesi / ordine      11      12      13   Media")
        for i in SEEDS:
            values = [r[field] for r in summary["rows"] if r["init"] == i]
            print(f"{i:>13}" + "".join(f"{v:8.2f}" for v in [*values, mean(values)]))
        values = list(summary[field]["by_order"].values())
        print("        Media" + "".join(f"{v:8.2f}" for v in [*values, mean(values)]))


def status(root):
    study = read_study(root)
    done = 0
    for i, j in product(SEEDS, repeat=2):
        path = location(root, i, j) / "run.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        state = record.get("status", "PENDING")
        done += state == "COMPLETED"
        print(f"Pesi {i}, ordine {j} | {state:12} | {record.get('epoch', 0):4}/{study['epochs']}")
    print(f"Completati {done}/9 | fold {study['fold']} | candidato {study['config']['candidate']}")
    path = root / "summary.json"
    if done == 9 and path.exists():
        summary = json.loads(path.read_text())
        if summary["study_id"] != study["study_id"]:
            raise ValueError("Riepilogo di un altro studio.")
        display(summary)


def launch(args):
    root = args.output_dir
    torch.set_num_threads(1)
    saved = read_study(root) if args.resume else None
    if not saved and any(p.name != ".lock" for p in root.iterdir()):
        raise ValueError("Directory non vuota. Per riprendere lo studio usa --resume.")
    device = resolve_device(args.device or (saved["device"] if saved else "cpu"))
    workers = args.workers or (1 if device.type == "cuda" else 9)
    if device.type == "cuda" and workers != 1:
        raise ValueError("Su CUDA usa --workers 1.")
    epochs = args.epochs if args.epochs is not None else (saved["epochs"] if saved else 1000)
    splits = load_splits(600)
    study, controls = prepare(device, epochs, splits[FOLD])
    if saved is not None:
        if study != saved:
            raise ValueError("Ripresa incompatibile. Controlla codice, ambiente, epoche e dati.")
    else:
        write_json(root / "study.json", study)
    todo = [(dict(candidate=i), j) for i, j in product(SEEDS, repeat=2)
            if not completed(root, study, i, j)]
    print(f"GraphSAGE +FA pyg142 | fold {FOLD}, candidato {CANDIDATE} | {len(todo)}/9 da eseguire"
          f" | massimo {epochs} epoche | {root}", flush=True)
    if todo:
        # Controlli rigenerabili dal manifest anche dopo una caduta al primo avvio.
        save_state(root / "controls.pt", controls)
        # Una cache temporanea evita di riscrivere i dati di eventuali altre campagne.
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
            graphs = load_enzymes(Path(tmp))
        group = ("graphsage", "fa", FOLD)
        workers = min(workers, len(todo))
        with worker_pool(workers, root, study, graphs, splits, execute) as pool:
            if pool is None:
                for job, j in todo:
                    print(execute(root, study, graphs, splits[FOLD], group, job, j,
                                  workers=1, stopping=lambda: False), flush=True)
            else:
                for _, result in parallel_stage(pool, workers, group, todo):
                    print(result, flush=True)
    display(summarize(root, study))
    print(f"9/9 verificati | {root / 'summary.csv'} | {root / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--workers", type=int, choices=range(1, 10))
    parser.add_argument("--epochs", type=int, help="Limite per una prova breve, massimo 1000.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = args.output_dir
    if args.epochs is not None and not 1 <= args.epochs <= 1000:
        parser.error("Servono da 1 a 1000 epoche.")
    if (args.status or args.resume) and not (root / "study.json").is_file():
        parser.error(f"Studio non ancora presente in {root}.")
    if args.status:
        return status(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
