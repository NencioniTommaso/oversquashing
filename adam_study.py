"""Confronto appaiato di due aggiornamenti di Adam per GraphSAGE pyg142, senza test."""

import argparse
import csv
import fcntl
import json
import resource
from contextlib import ExitStack
from copy import deepcopy
from io import StringIO
from itertools import product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch_geometric.data import Batch

import seed_study as seeds
from ablation import read_study, save_state
from campaign_store import fingerprint as manifest_hash
from dataset import load_enzymes, load_splits
from diagnose_gradients import Trace, norm, vector, write_rows
from experiment_log import environment, write_json
from parallel_runs import parallel_stage, worker_pool
from protocol import digest
from train import build_model, resolve_device
from training import evaluate, train_epoch

OUTPUT = Path("results/graphsage-adam")
VARIANTS = ("base", "fa")
METHODS = ("modern", "historical")
PAIRS = tuple(product(VARIANTS, seeds.SEEDS, seeds.SEEDS))
LOGS = ("epochs.csv", "steps.csv")
ARTIFACTS = ("resume.pt", "distance.csv") + tuple(
    f"{method}/{name}" for method in METHODS for name in (*LOGS, "best.pt"))
BETAS = (0.9, 0.999)
EPS = 1e-8


class HistoricalAdam(torch.optim.Optimizer):
    """Caso denso del candidato 55. Riproduce il primo momento di torch 1.4."""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr, betas=BETAS, eps=EPS))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                # torch/optim/adam.py v1.4.0, righe 85–87. La moltiplicazione
                # arrotonda già in float32 prima della somma. In 2.8 si usa lerp_.
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                # Manteniamo il resto del percorso a singolo tensore di torch 2.8.
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                den = (v.sqrt() / (1 - beta2 ** t) ** 0.5).add_(group["eps"])
                p.addcdiv_(m, den, value=-group["lr"] / (1 - beta1 ** t))


def make_model(variant, method, params, initial, device):
    model, opt, _ = build_model("graphsage", variant, params, device, operators="pyg142")
    model.load_state_dict(initial)
    if method == "historical":
        opt = HistoricalAdam(model.parameters(), params["learning_rate"])
    elif method == "modern":
        # Usiamo Adam nativo. Anche su CUDA escludiamo le varianti multi-tensore.
        opt.param_groups[0].update(foreach=False, fused=False, betas=BETAS, eps=EPS)
    else:
        raise ValueError(f"Ottimizzatore sconosciuto {method}")
    return model, opt


def reference_hashes(template):
    """Salva solo le impronte dei log originali. La ripresa non dipende dall'archivio."""
    root = seeds.OUTPUT
    if template["epochs"] != 1000 or not (root / "study.json").is_file():
        return None
    old = read_study(root)
    fields = ("fold", "config", "epochs", "patience", "initial_hashes", "order_hashes",
              "validation_hash", "probe_indices", "device")
    if any(old[k] != template[k] for k in fields) or old["campaign"]["data"] != template["campaign"]["data"]:
        return None
    logs = {}
    for i, j in product(seeds.SEEDS, repeat=2):
        if not seeds.completed(root, old, i, j):
            return None
        folder = seeds.location(root, i, j)
        logs[f"{i}-{j}"] = {name: digest(folder / name) for name in LOGS}
    return dict(study_id=old["study_id"], logs=logs)


def prepare(device, epochs, split, saved=None):
    template, controls = seeds.prepare(device, epochs, split)
    reference = saved["reference"] if saved else reference_hashes(template)
    study = dict(template)
    del study["study_id"], study["variant"]
    study.update(variants=list(VARIANTS), methods=list(METHODS), reference=reference,
                 betas=list(BETAS), eps=EPS, foreach=False, fused=False,
                 first_moment=dict(modern="lerp_", historical="mul_ + add_"))
    study["scripts"]["adam_study.py"] = digest(Path(__file__))
    return dict(study, study_id=manifest_hash(study)), controls


def checked_controls(root, study):
    controls = torch.load(root / "controls.pt", map_location="cpu", weights_only=True)
    if seeds.fingerprint([controls["val"]]) != study["validation_hash"]:
        raise ValueError("Ordini di validation alterati.")
    for i in seeds.SEEDS:
        if (seeds.fingerprint(controls["initial"][i].values()) != study["initial_hashes"][str(i)]
                or seeds.fingerprint([controls["train"][i]]) != study["order_hashes"][str(i)]):
            raise ValueError(f"Pesi o ordini di training alterati per il seed {i}.")
    return controls


class Run:
    """Uno dei due training. Ogni modello ha propri gradienti, momenti e arresto."""

    def __init__(self, stack, folder, study, key, method, initial):
        self.study, self.key = study, (*key, method)
        self.device = torch.device(study["device"])
        self.model, self.opt = make_model(key[1], method, study["config"]["params"], initial, self.device)
        initial_hash = seeds.fingerprint(p.cpu() for p in self.model.state_dict().values())
        if initial_hash != study["initial_hashes"][str(key[2])]:
            raise ValueError("Pesi iniziali diversi dai controlli.")
        self.epoch, self.best = 0, None
        self.trace = Trace(self.model)
        self.trace.attach(self.opt)
        stack.callback(self.trace.close)
        self.snapshots = []
        self.folder = folder / method
        self.folder.mkdir(exist_ok=True)
        self.metrics, self.steps = [stack.enter_context((self.folder / name).open("a+")) for name in LOGS]

    def done(self):
        return self.epoch >= self.study["epochs"] or (
            self.best is not None and self.epoch - self.best["epoch"] >= self.study["patience"])

    def progress(self):
        return dict(epoch=self.epoch, done=self.done(), best_epoch=self.best["epoch"],
                    best_val_acc=self.best["val_acc"])

    def state(self):
        return dict(epoch=self.epoch, best=self.best, model=self.model.state_dict(),
                    optimizer=self.opt.state_dict())

    def restore(self, state):
        self.epoch, self.best = state["epoch"], state["best"]
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])

    def advance(self, train, val, probe, order, val_order, compare):
        self.epoch += 1
        size = self.study["config"]["batch_size"]
        self.trace.rows.clear()
        self.snapshots.clear()

        def capture(*args):
            # vector concatena copie detached. I passi successivi modificano i
            # parametri in-place, ma lasciano intatte le copie di questa epoca.
            self.snapshots.append(vector(self.model.parameters()))

        with ExitStack() as stack:
            if compare:
                stack.enter_context(self.opt.register_step_post_hook(capture))
            loss, acc = train_epoch(self.model, seeds.loader(train, order, size), self.opt, self.device)
        vloss, vacc = evaluate(self.model, seeds.loader(val, val_order, size), self.device)
        scores = dict(epoch=self.epoch, train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc)
        if self.best is None or vacc >= self.best["val_acc"]:
            self.best = deepcopy(dict(**scores, key=self.key, model=self.model.state_dict(),
                                      optimizer=self.opt.state_dict(), operators="pyg142"))
        # Stesse colonne e unità di seed_study per verificare il replay byte per byte.
        rows = self.trace.rows
        if sum(r["n"] for r in rows) != len(train):
            raise ValueError("Traccia di training incompleta.")
        write_rows(self.steps, [dict(epoch=self.epoch, batch=k, **r) for k, r in enumerate(rows, 1)])
        grads = [r["grad"] for r in rows]
        row = dict(**scores, train_order=seeds.fingerprint([order]), val_order=seeds.fingerprint([val_order]),
                   silent_pct=100 * sum(r["silent"] for r in rows) / len(train),
                   probe_silent_pct=seeds.probe_silent(self.model, probe), median_grad=median(grads),
                   max_grad=max(grads), zero_body=sum(r["grad_body"] == 0 for r in rows))
        write_rows(self.metrics, [row])


def distances(epoch, modern, historical):
    rows = []
    for k, (new, old) in enumerate(zip(modern, historical, strict=True), 1):
        # Stessa sottrazione float32 della sonda iniziale, norme in float64.
        diff = old - new
        rows.append(dict(epoch=epoch, batch=k, step=(epoch - 1) * len(modern) + k,
                         relative=norm(diff) / norm(new), max_abs=diff.abs().max().item()))
    return rows


def restore_pair(path, key, runs, files):
    elapsed, offsets = 0., [0] * len(files)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError(f"Checkpoint di un'altra coppia in {path}.")
        for method, run in runs.items():
            run.restore(state[method])
        elapsed, offsets = state["elapsed"], state["offsets"]
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    # Una sola transazione per entrambi i modelli e tutti e cinque i CSV.
    for file, offset in zip(files, offsets, strict=True):
        if file.tell() < offset:
            raise ValueError(f"CSV troncato in {file.name}")
        file.seek(offset)
        file.truncate()
    return elapsed


def fit_pair(folder, study, key, record, controls, train, val, stopping):
    start = perf_counter()
    _, _, i, j = key
    probe = Batch.from_data_list(train[:study["config"]["batch_size"]]).to(study["device"])
    with ExitStack() as stack:
        runs = {m: Run(stack, folder, study, key, m, controls["initial"][i]) for m in METHODS}
        distance = stack.enter_context((folder / "distance.csv").open("a+"))
        files = [distance] + [f for run in runs.values() for f in (run.metrics, run.steps)]
        path = folder / "resume.pt"
        elapsed = restore_pair(path, key, runs, files)
        while active := [run for run in runs.values() if not run.done()]:
            if stopping():
                raise KeyboardInterrupt
            index = active[0].epoch
            compare = len(active) == 2
            for run in active:
                if run.epoch != index:
                    raise ValueError("Training attivi fuori sincronia.")
                run.advance(train, val, probe, controls["train"][j][index], controls["val"][index], compare)
            epoch = index + 1
            if compare:
                write_rows(distance, distances(epoch, runs["modern"].snapshots, runs["historical"].snapshots))
            if epoch == 1 or epoch % 10 == 0 or any(run.done() for run in active):
                seconds = elapsed + perf_counter() - start
                save_state(path, dict(key=key, elapsed=seconds, offsets=[f.tell() for f in files],
                                      rng=torch.get_rng_state(),
                                      cuda_rng=torch.cuda.get_rng_state() if probe.x.is_cuda else None,
                                      **{m: r.state() for m, r in runs.items()}))
                record.update(seconds=seconds, runs={m: r.progress() for m, r in runs.items()})
                write_json(folder / "run.json", record)
        # Anche una caduta tra l'ultimo resume.pt e run.json deve essere recuperabile.
        for run in runs.values():
            save_state(run.folder / "best.pt", run.best)
        record.update(seconds=elapsed + perf_counter() - start,
                      runs={m: r.progress() for m, r in runs.items()})


def execute(root, study, graphs, split, group, job, seed, *, workers, stopping):
    variant, i, j = job["variant"], job["candidate"], seed
    folder = seeds.location(root / variant, i, j)
    folder.mkdir(parents=True, exist_ok=True)
    key = (study["study_id"], variant, i, j)
    record = dict(key=key, workers=workers, environment=environment(torch.device(study["device"])),
                  status="RUNNING")
    path = folder / "run.json"
    write_json(path, record)
    try:
        controls = checked_controls(root, study)
        torch.manual_seed(i)
        train, val = ([graphs[k] for k in ids] for ids in split[:2])
        fit_pair(folder, study, key, record, controls, train, val, stopping)
        record["files"] = {name: digest(folder / name) for name in ARTIFACTS}
        record["status"] = "COMPLETED"
    except BaseException as exc:
        record.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                      error=repr(exc))
        raise
    finally:
        record["peak_ram_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        write_json(path, record)
    return (f"{variant} | pesi {i}, ordine {j} | {record['runs']['modern']['epoch']} epoche moderno"
            f" | {record['runs']['historical']['epoch']} storico | {record['seconds']:.1f} s"
            f" | {record['peak_ram_mib']:.0f} MiB")


def read_record(root, study, variant, i, j, *, verify=False):
    folder = seeds.location(root / variant, i, j)
    path = folder / "run.json"
    if not path.exists():
        return dict(status="PENDING")
    record = json.loads(path.read_text())
    if record["key"] != [study["study_id"], variant, i, j]:
        raise ValueError(f"Cartella di un'altra coppia in {folder}.")
    if verify and record["status"] == "COMPLETED":
        for name in ARTIFACTS:
            if digest(folder / name) != record["files"][name]:
                raise ValueError(f"File alterato in {folder / name}.")
    return record


def run_metrics(folder, study, controls, variant, i, j, method):
    with (folder / "epochs.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    for e, row in enumerate(epochs, 1):
        if (int(row["epoch"]) != e or row["train_order"] != seeds.fingerprint([controls["train"][j][e-1]])
                or row["val_order"] != seeds.fingerprint([controls["val"][e-1]])):
            raise ValueError(f"Sequenza incoerente in {folder}, epoca {e}.")
    best = max(epochs, key=lambda r: (float(r["val_acc"]), int(r["epoch"])))
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["key"] != (study["study_id"], variant, i, j, method)
            or any(checkpoint[k] != float(best[k]) for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc"))
            or len(epochs) != min(study["epochs"], int(best["epoch"]) + study["patience"])):
        raise ValueError(f"Checkpoint o arresto incoerente in {folder}.")
    h = study["horizon"]
    if len(epochs) < h:
        raise ValueError("Orizzonte di confronto incompleto.")
    acc = [100 * float(r["train_acc"]) for r in epochs]
    # Per la soglia contiamo le risposte corrette, evitando l'arrotondamento
    # float32 dei batch. La selezione del checkpoint usa invece val_acc originale.
    n = controls["train"][j].shape[1]
    first = next((e for e, a in enumerate(acc, 1) if 2 * round(a * n / 100) >= n), None)
    return dict(variant=variant, init=i, order=j, method=method, epochs=len(epochs),
                best_epoch=int(best["epoch"]), val_pct=100 * float(best["val_acc"]),
                horizon=h, peak_common_pct=max(acc[:h]), peak_all_pct=max(acc),
                first_50_epoch=first, last_50_pct=mean(acc[-50:]),
                silent_common_pct=mean(float(r["silent_pct"]) for r in epochs[:h]),
                probe_common_pct=mean(float(r["probe_silent_pct"]) for r in epochs[:h]),
                max_grad_common=max(float(r["max_grad"]) for r in epochs[:h]))


def distance_metrics(folder, common_epochs, steps_per_epoch):
    first, count = None, 0
    with (folder / "distance.csv").open() as stream:
        for count, row in enumerate(csv.DictReader(stream), 1):
            epoch, batch = divmod(count - 1, steps_per_epoch)
            if (int(row["step"]), int(row["epoch"]), int(row["batch"])) != (count, epoch + 1, batch + 1):
                raise ValueError(f"Passi fuori sequenza in {folder}.")
            if first is None and float(row["max_abs"]) > 0:
                first = count
    if count != common_epochs * steps_per_epoch:
        raise ValueError(f"Confronto incompleto in {folder}.")
    return dict(common_steps=count, first_different_step=first, final_common_distance=float(row["relative"]))


def summarize(root, study, *, verify_only=False):
    controls = checked_controls(root, study)
    steps = len(controls["train"][seeds.SEEDS[0]][0].split(study["config"]["batch_size"]))
    rows, pairs = [], []
    for variant, i, j in PAIRS:
        record = read_record(root, study, variant, i, j, verify=True)
        if record["status"] != "COMPLETED":
            raise ValueError(f"Coppia incompleta {variant}, {i}, {j}.")
        folder = seeds.location(root / variant, i, j)
        modern, historical = [run_metrics(folder / m, study, controls, variant, i, j, m) for m in METHODS]
        rows.extend([modern, historical])
        common = min(modern["epochs"], historical["epochs"])
        replay = None
        if variant == "fa" and study["reference"]:
            expected = study["reference"]["logs"][f"{i}-{j}"]
            replay = all(record["files"][f"modern/{name}"] == expected[name] for name in LOGS)
        pairs.append(dict(variant=variant, init=i, order=j, replay_matches=replay,
                          delta_peak_pp=historical["peak_common_pct"] - modern["peak_common_pct"],
                          delta_val_pp=historical["val_pct"] - modern["val_pct"],
                          **distance_metrics(folder, common, steps)))
    contrasts = {v: {k: mean(r[k] for r in pairs if r["variant"] == v)
                     for k in ("delta_peak_pp", "delta_val_pp")} for v in VARIANTS}
    contrasts["fa_minus_base"] = {k: contrasts["fa"][k] - contrasts["base"][k] for k in contrasts["base"]}
    for name, table in (("summary", rows), ("paired", pairs)):
        stream = StringIO()
        write_rows(stream, table)
        path = root / f"{name}.csv"
        data = stream.getvalue().encode()
        if verify_only:
            if path.read_bytes() != data:
                raise ValueError(f"Tabella incoerente in {path}.")
        else:
            tmp = path.with_suffix(".csv.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
    result = dict(study_id=study["study_id"], rows=rows, pairs=pairs, contrasts=contrasts)
    if verify_only:
        if json.loads((root / "summary.json").read_text()) != result:
            raise ValueError("Riepilogo JSON diverso dai dati delle coppie.")
    else:
        write_json(root / "summary.json", result)
    return result


def display(summary):
    print(f"Storico − moderno | picco train nelle prime {summary['rows'][0]['horizon']} epoche"
          " | validation al checkpoint")
    for v, label in (("base", "Base"), ("fa", "+FA"), ("fa_minus_base", "Interazione (+FA − base)")):
        row = summary["contrasts"][v]
        print(f"{label} | {row['delta_peak_pp']:+.2f} pp | {row['delta_val_pp']:+.2f} pp")
    checks = [r["replay_matches"] for r in summary["pairs"] if r["replay_matches"] is not None]
    if checks:
        print(f"Log +FA moderno identici all'archivio {sum(checks)}/{len(checks)}")
        if not all(checks):
            print("Attenzione, controllare replay_matches in paired.csv.")
    else:
        print("Confronto con l'archivio precedente assente.")


def status(root):
    study = read_study(root)
    done = 0
    for v, i, j in PAIRS:
        record = read_record(root, study, v, i, j)
        done += record["status"] == "COMPLETED"
        progress = []
        for method in METHODS:
            r = record.get("runs", {}).get(method, {})
            progress.append(f"{r.get('epoch', 0):4}" + (" ✓" if r.get("done") else "  "))
        print(f"{v:4} | pesi {i} ordine {j} | {record['status']:11} | moderno {progress[0]}"
              f" | storico {progress[1]}")
    print(f"Coppie completate {done}/{len(PAIRS)} | massimo {study['epochs']} epoche per training")
    path = root / "summary.json"
    if done == len(PAIRS) and path.exists():
        summary = json.loads(path.read_text())
        if summary["study_id"] != study["study_id"]:
            raise ValueError("Riepilogo di un altro studio.")
        display(summary)
    elif done == len(PAIRS):
        print("Riepilogo in attesa di verifica. Se il processo si è interrotto usa --resume.")


def launch(args):
    root = args.output_dir
    torch.set_num_threads(1)
    saved = read_study(root) if args.resume else None
    if not saved and any(p.name != ".lock" for p in root.iterdir()):
        raise ValueError("Directory non vuota. Per riprendere lo studio usa --resume.")
    device = resolve_device(args.device or (saved["device"] if saved else "cpu"))
    workers = args.workers or (1 if device.type == "cuda" else len(PAIRS))
    if device.type == "cuda" and workers != 1:
        raise ValueError("Su CUDA usa --workers 1.")
    epochs = args.epochs or (saved["epochs"] if saved else 1000)
    splits = load_splits(600)
    study, controls = prepare(device, epochs, splits[seeds.FOLD], saved)
    if saved and saved != study:
        raise ValueError("Ripresa incompatibile. Controlla codice, ambiente, epoche e dati.")
    if not saved:
        write_json(root / "study.json", study)
    if (root / "controls.pt").exists():
        checked_controls(root, study)
    else:
        save_state(root / "controls.pt", controls)
    todo = [(dict(variant=v, candidate=i), j) for v, i, j in PAIRS
            if read_record(root, study, v, i, j, verify=True)["status"] != "COMPLETED"]
    print(f"GraphSAGE pyg142 | fold {seeds.FOLD}, candidato {seeds.CANDIDATE}"
          f" | {len(todo)}/{len(PAIRS)} coppie da eseguire | massimo {epochs} epoche | {root}")
    print("Confronto +FA con lo studio dei seed", "attivo" if study["reference"] else "assente", flush=True)
    if todo:
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
            graphs = load_enzymes(Path(tmp))
        group = ("graphsage", "adam", seeds.FOLD)
        workers = min(workers, len(todo))
        with worker_pool(workers, root, study, graphs, splits, execute) as pool:
            if pool is None:
                for job, j in todo:
                    print(execute(root, study, graphs, splits[seeds.FOLD], group, job, j,
                                  workers=1, stopping=lambda: False), flush=True)
            else:
                for _, result in parallel_stage(pool, workers, group, todo):
                    print(result, flush=True)
    display(summarize(root, study))
    print(f"{len(PAIRS)}/{len(PAIRS)} coppie verificate | {root / 'summary.csv'} | {root / 'paired.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--workers", type=int, choices=range(1, len(PAIRS) + 1))
    parser.add_argument("--epochs", type=int, help="Limite per una prova breve, massimo 1000.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Controlla l'archivio completo senza scrivere.")
    args = parser.parse_args()
    root = args.output_dir
    if args.epochs is not None and not 1 <= args.epochs <= 1000:
        parser.error("Servono da 1 a 1000 epoche.")
    if (args.status or args.resume or args.verify) and not (root / "study.json").is_file():
        parser.error(f"Studio non ancora presente in {root}.")
    if args.status:
        return status(root)
    if args.verify:
        display(summarize(root, read_study(root), verify_only=True))
        print(f"{len(PAIRS)} coppie e riepiloghi verificati | {root}")
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
