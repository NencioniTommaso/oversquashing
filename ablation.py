"""Confronto appaiato delle quattro condizioni GraphSAGE +FA. Solo train e validation."""

import argparse
import copy
import fcntl
import json
import os
import resource
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from campaign_store import fingerprint, new_manifest
from dataset import BenchmarkSampler, load_enzymes, load_splits
from diagnose_gradients import Trace, norm, skip_test, vector, write_rows
from experiment_log import environment, write_json
from models import GraphSAGE
from models.fa import fully_adjacent_edges
from parallel_runs import parallel_stage, worker_pool
from protocol import digest
from train import resolve_device
from training import evaluate, train_epoch

ARMS = ("original", "mean", "clip", "leaky")
DEFAULT_FOLD = 3
CANDIDATE = 55
CLIP = 1.0
SLOPE = 0.01
OUTPUT = Path("results/ablation")


class StudyModel(GraphSAGE):
    """Caso specifico a tre livelli add. Stesse matrici e inizializzazione di GraphSAGE."""

    def __init__(self, arm, params):
        if arm not in ARMS or params["aggregation"] != "add":
            raise ValueError("Configurazione fuori dal confronto.")
        super().__init__(21, params["hidden_dim"], 6, num_layers=params["num_layers"],
                         aggregation="add", use_fa=True, operators="pyg142")
        self.arm = arm
        if arm == "mean":
            self.convs[-1].aggr = "mean"

    def forward(self, data):
        # Il forward del benchmark fissa torch.relu. Qui rendiamo esplicita
        # la sola scelta dell'attivazione, senza modificare i sorgenti storici.
        x = data.x
        levels = []
        for i, conv in enumerate(self.convs):
            edges = fully_adjacent_edges(data.batch) if i == len(self.convs)-1 else data.edge_index
            x = conv(x, edges)
            levels.append(x)
        pooled = self.pool(torch.cat(levels, dim=1), data.batch)
        z = self.fc1(pooled)
        h = F.leaky_relu(z, negative_slope=SLOPE) if self.arm == "leaky" else torch.relu(z)
        return self.fc2(h)


class StudyTrace(Trace):
    def __init__(self, model):
        super().__init__(model)
        self.handles.append(model.fc2.register_forward_pre_hook(self.hidden))

    @torch.no_grad()
    def hidden(self, layer, inputs):
        if self.model.training:
            # La diagnosi originale conta z <= 0. Con LeakyReLU, h può
            # conservare informazione negativa anche senza valori positivi.
            self.row["nonpositive"] = self.row.pop("silent")
            self.row["silent"] = int((inputs[0] == 0).all(dim=1).sum())

    def before(self, optimizer, args, kwargs):
        super().before(optimizer, args, kwargs)
        self.row["grad_applied"] = self.row["grad"]
        if self.model.arm == "clip":
            # Un solo coefficiente per tutti i parametri, dopo backward e prima
            # dei momenti di Adam. La norma restituita da clip è quella iniziale.
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP, error_if_nonfinite=True)
            self.row["grad_applied"] = norm(vector(p.grad for p in self.model.parameters()))


class RecordedSampler(BenchmarkSampler):
    def __iter__(self):
        # Materializziamo l'unica permutazione, senza una seconda estrazione.
        order = list(super().__iter__())
        self.order_hash = fingerprint(order)
        return iter(order)


def make_study_loaders(graphs, split, size):
    return tuple(DataLoader([graphs[i] for i in ids], batch_size=size,
                            sampler=RecordedSampler(len(ids))) for ids in split[:2])


def output_dir(fold):
    return OUTPUT if fold == DEFAULT_FOLD else OUTPUT.with_name(f"ablation-fold-{fold}")


def make_study(device, epochs, fold=DEFAULT_FOLD):
    m = new_manifest(device, 1, "pyg142")
    spec = m["protocol"]
    if fold not in range(spec["folds"]):
        raise ValueError(f"Fold non valido: {fold}")
    config = spec["graphsage"][CANDIDATE - 1]
    if config["candidate"] != CANDIDATE or config["monitor"] != "val_acc":
        raise ValueError("Candidato errato.")
    env = environment(device)
    scripts = [Path(__file__), Path(__file__).with_name("diagnose_gradients.py")]
    study = dict(arms=list(ARMS), fold=fold, seeds=spec["final_seeds"], config=config,
                 epochs=epochs, patience=spec["patience"], clip=CLIP, slope=SLOPE,
                 optimizer="Adam", weight_decay=0, device=str(device), threads=1,
                 campaign=m, scripts={p.name: digest(p) for p in scripts},
                 cpu=env["cpu"], gpu=env.get("gpu"),
                 flags={k: os.getenv(k) for k in ("ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS",
                                                  "MKL_CBWR", "OMP_NUM_THREADS")})
    return dict(study, study_id=fingerprint(study))


def read_study(root):
    study = json.loads((root / "study.json").read_text())
    saved = study.pop("study_id")
    if saved != fingerprint(study):
        raise ValueError("Manifest della prova alterato.")
    return dict(study, study_id=saved)


def save_state(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def restore(folder, key, model, opt, files):
    path = folder / "resume.pt"
    epoch, best, elapsed = 0, None, 0.
    offsets = [0] * len(files)
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["key"] != key:
            raise ValueError("Stato di un'altra prova.")
        epoch, best, elapsed = state["epoch"], state["best"], state["elapsed"]
        offsets = state["offsets"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    # Una caduta dopo il flush dei CSV può aver lasciato epoche in più.
    for file, offset in zip(files, offsets, strict=True):
        if file.tell() < offset:
            raise ValueError(f"CSV troncato: {file.name}")
        file.seek(offset)
        file.truncate()
    return epoch, best, elapsed


def fit_study(folder, study, record, model, opt, loaders, test_size, stopping):
    start_time = perf_counter()
    train, val = loaders
    device = torch.device(study["device"])
    trace = StudyTrace(model)
    trace.attach(opt)
    key = (study["study_id"], record["arm"], record["seed"])
    with (folder / "steps.csv").open("a+") as steps, (folder / "epochs.csv").open("a+") as epochs:
        files = (steps, epochs)
        epoch, best, elapsed = restore(folder, key, model, opt, files)
        while epoch < study["epochs"] and (best is None or epoch-best["epoch"] < study["patience"]):
            if stopping():
                raise KeyboardInterrupt
            epoch += 1
            trace.rows.clear()
            loss, acc = train_epoch(model, train, opt, device)
            skip_test(test_size, train.batch_size)
            vloss, vacc = evaluate(model, val, device)
            if best is None or vacc >= best["val_acc"]:
                # state_dict da solo condivide i tensori del modello in training.
                best = copy.deepcopy(dict(epoch=epoch, arm=model.arm, operators="pyg142",
                                          seed=record["seed"], study_id=study["study_id"],
                                          model=model.state_dict(), optimizer=opt.state_dict(),
                                          train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc))
            write_rows(steps, [dict(epoch=epoch, batch=i, **r) for i, r in enumerate(trace.rows, 1)])
            count = sum(r["n"] for r in trace.rows)
            row = dict(epoch=epoch, train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc,
                       train_order=train.sampler.order_hash, val_order=val.sampler.order_hash,
                       silent_pct=100 * sum(r["silent"] for r in trace.rows) / count,
                       nonpositive_pct=100 * sum(r["nonpositive"] for r in trace.rows) / count,
                       zero_body=sum(r["grad_body"] == 0 for r in trace.rows))
            write_rows(epochs, [row])
            if epoch % 10 == 0 or epoch == study["epochs"] or epoch-best["epoch"] >= study["patience"]:
                seconds = elapsed + perf_counter() - start_time
                save_state(folder / "resume.pt", dict(
                    key=key, epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                    best=best, offsets=[f.tell() for f in files], elapsed=seconds,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
                record.update(epoch=epoch, best_epoch=best["epoch"], best_val_acc=best["val_acc"],
                              seconds=seconds, peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
                write_json(folder / "run.json", record)
    trace.close()
    save_state(folder / "best.pt", best)


def completed(folder, study, arm, seed):
    path = folder / "run.json"
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    if (r["study_id"], r["arm"], r["seed"]) != (study["study_id"], arm, seed):
        raise ValueError(f"Identità errata in {folder}")
    if r["status"] != "COMPLETED":
        return False
    for name in ("best.pt", "resume.pt", "epochs.csv", "steps.csv"):
        if digest(folder / name) != r["files"][name]:
            raise ValueError(f"File alterato in {folder}: {name}")
    return True


def execute(root, study, graphs, split, group, job, seed, *, workers, stopping):
    arm = job["candidate"]
    folder = root / arm / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    params = study["config"]["params"]
    device = torch.device(study["device"])
    torch.manual_seed(seed)
    model = StudyModel(arm, params).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    loaders = make_study_loaders(graphs, split, study["config"]["batch_size"])
    record = dict(study_id=study["study_id"], arm=arm, seed=seed, workers=workers,
                  environment=environment(device), status="RUNNING",
                  initialization=fingerprint(vector(model.parameters()).tolist()))
    path = folder / "run.json"
    write_json(path, record)
    try:
        fit_study(folder, study, record, model, opt, loaders, len(split[2]), stopping)
        files = {f: digest(folder / f) for f in ("best.pt", "resume.pt", "steps.csv", "epochs.csv")}
        # Il processo può essersi fermato fra l'ultimo salvataggio e il riepilogo.
        last = torch.load(folder / "resume.pt", weights_only=True, map_location="cpu")
        record.update(status="COMPLETED", files=files, epoch=last["epoch"], seconds=last["elapsed"],
                      peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      best_epoch=last["best"]["epoch"], best_val_acc=last["best"]["val_acc"])
    except BaseException as exc:
        record.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                      error=repr(exc))
        raise
    finally:
        write_json(path, record)
    return f"{arm} s{seed} | {record['epoch']} epoche | {record['seconds']:.1f} s | {record['peak_ram_mib']:.0f} MiB"


def jobs(study):
    for arm in study["arms"]:
        for seed in study["seeds"]:
            yield {"candidate": arm}, seed


def status(root):
    study = read_study(root)
    print(f"Fold {study['fold']} | candidato {study['config']['candidate']}")
    for job, seed in jobs(study):
        arm = job["candidate"]
        path = root / arm / f"seed-{seed}" / "run.json"
        r = json.loads(path.read_text()) if path.exists() else {}
        print(f"{arm:9} s{seed} {r.get('status', 'PENDING'):12} {r.get('epoch', 0)}/{study['epochs']}")


def launch(args):
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    if device.type == "cuda" and args.workers != 1:
        raise ValueError("Su CUDA usa --workers 1.")
    root = args.output_dir
    study = make_study(device, args.epochs, args.fold)
    path = root / "study.json"
    if path.exists():
        saved = read_study(root)
        if not args.resume or saved["fold"] != args.fold:
            raise ValueError("Verifica --fold e usa --resume solo per lo stesso studio.")
        # I risultati già conclusi prima dell'aggiunta di --fold rimangono
        # verificabili. Mai riprendere uno stato parziale con codice diverso.
        if (saved != study and dict(saved, scripts=study["scripts"], study_id=study["study_id"]) == study and
                all(completed(root / arm / f"seed-{seed}", saved, arm, seed)
                    for arm in ARMS for seed in study["seeds"])):
            print("Studio precedente già completo. Verificati i 12 run salvati.")
            return
        if saved != study:
            raise ValueError("Serve --resume con lo stesso protocollo, ambiente e codice.")
    else:
        if args.resume or any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Scegli una directory vuota per iniziare.")
        write_json(path, study)
    todo = [(job, seed) for job, seed in jobs(study)
            if not completed(root / job["candidate"] / f"seed-{seed}", study, job["candidate"], seed)]
    if not todo:
        print("12 run già completi e verificati.")
        return
    graphs = load_enzymes(force_reload=True)
    splits = load_splits(len(graphs))
    group = ("graphsage", "fa", study["fold"])
    with worker_pool(args.workers, root, study, graphs, splits, execute) as pool:
        if pool is None:
            for job, seed in todo:
                print(execute(root, study, graphs, splits[study["fold"]], group, job, seed,
                              workers=1, stopping=lambda: False), flush=True)
        else:
            for _, result in parallel_stage(pool, args.workers, group, todo):
                print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fold", type=int, choices=range(10))
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.fold is None:
        if (args.resume or args.status) and args.output_dir is not None:
            args.fold = read_study(args.output_dir)["fold"]
        else:
            args.fold = DEFAULT_FOLD
    args.output_dir = args.output_dir or output_dir(args.fold)
    if args.status:
        if read_study(args.output_dir)["fold"] != args.fold:
            parser.error("Fold diverso da quello registrato.")
        return status(args.output_dir)
    if not 1 <= args.epochs <= 1000 or not 1 <= args.workers <= 12:
        parser.error("Servono 1–1000 epoche e 1–12 processi.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
