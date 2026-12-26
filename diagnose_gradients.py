"""Diagnosi CPU di GraphSAGE +FA pyg142, fold 3, candidato 55. Nessun test."""

import argparse
import csv
import json
import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from campaign_store import artifact_hashes, compatible_sources, new_manifest, read_manifest
from dataset import BenchmarkSampler, load_enzymes, load_splits, make_loaders
from experiment_log import environment, write_json
from protocol import digest
from train import build_model
from training import evaluate, train_epoch

CPU = torch.device("cpu")


def vector(tensors):
    # cat alloca una copia. Il passo in-place di Adam non altera la fotografia.
    return torch.cat([x.detach().flatten() for x in tensors])


def norm(x):
    return x.double().norm().item()


class Trace:
    """Legge attivazioni, gradienti dopo backward e variazioni dopo Adam."""

    def __init__(self, model):
        self.model = model
        self.layers = {f"conv{i}": layer for i, layer in enumerate(model.convs, 1)}
        self.layers.update(fc1=model.fc1, fc2=model.fc2)
        self.rows = []
        self.handles = [model.fc1.register_forward_hook(self.features),
                        model.register_forward_hook(self.prediction)]

    def attach(self, optimizer):
        self.handles += [optimizer.register_step_pre_hook(self.before),
                         optimizer.register_step_post_hook(self.after)]

    def close(self):
        for handle in self.handles:
            handle.remove()

    @torch.no_grad()
    def features(self, layer, inputs, output):
        if not self.model.training:
            return
        # Dopo il pooling le colonne sono blocchi [grafi, hidden] per profondità.
        self.row = {}
        for i, block in enumerate(inputs[0].chunk(len(self.model.convs), dim=1), 1):
            self.row[f"rms{i}"] = norm(block) / math.sqrt(block.numel())
        active = output > 0
        self.row.update(n=len(output), active=int(active.sum()),
                        silent=int((~active.any(dim=1)).sum()), max_pre=float(output.max()))

    @torch.no_grad()
    def prediction(self, model, inputs, logits):
        if model.training:
            self.row.update(loss=F.cross_entropy(logits, inputs[0].y).item(),
                            peak_logit=float(logits.abs().max()))

    def gradients(self):
        groups = []
        for name, layer in self.layers.items():
            grad = vector(p.grad for p in layer.parameters())
            self.row[f"grad_{name}"] = norm(grad)
            groups.append(grad)
        self.row.update(grad=norm(torch.cat(groups)), grad_body=norm(torch.cat(groups[:-1])),
                        grad_weight=norm(self.model.fc2.weight.grad),
                        grad_bias=norm(self.model.fc2.bias.grad))
        if not all(math.isfinite(x) for x in self.row.values()):
            raise FloatingPointError("Misura non finita prima di Adam.")
        return self.row

    def before(self, optimizer, args, kwargs):
        self.gradients()
        self.previous = vector(self.model.parameters())

    def after(self, optimizer, args, kwargs):
        delta = norm(vector(self.model.parameters()) - self.previous)
        if not math.isfinite(delta):
            raise FloatingPointError("Passo non finito.")
        self.rows.append(dict(self.row, delta=delta, relative=delta / norm(self.previous)))


def probe(model, batch):
    """Stessi pesi e stessi grafi. Si cambia solo l'aggregazione finale."""
    last = model.convs[-1]
    original = last.aggr
    trace = Trace(model)
    model.train()
    rows = []
    try:
        for reduction in ("add", "mean"):
            last.aggr = reduction
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(batch), batch.y).backward()
            rows.append(dict(reduction=reduction, **trace.gradients()))
    finally:
        last.aggr = original
        model.zero_grad(set_to_none=True)
        trace.close()
    return rows


def write_rows(file, rows):
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    if file.tell() == 0:
        writer.writeheader()
    writer.writerows(rows)
    file.flush()


def reference(root, seed):
    saved = read_manifest(root)
    current = new_manifest(CPU, 1, "pyg142")
    if not compatible_sources(saved, current):
        raise ValueError("Sorgenti della campagna incompatibili.")
    for key in ("operators", "protocol", "data", "threads", "device"):
        if saved[key] != current[key]:
            raise ValueError(f"Campagna incompatibile per {key}")
    parent = root / f"ENZYMES/graphsage/fa/fold-3/seed-{seed}"
    path, = parent.glob("*/config.json")
    config = json.loads(path.read_text())
    folder = path.parent
    summary = json.loads((folder / "summary.json").read_text())
    if (config["campaign_id"] != saved["campaign_id"] or config["candidate"] != 55
            or config["seed"] != seed or config["stage"] != "assessment"
            or config["models"]["graphsage"]["aggregation"] != "add"
            or summary["status"] != "COMPLETED" or summary["artifacts"] != artifact_hashes(folder)):
        raise ValueError(f"Run inatteso o incompleto in {folder}")
    with (folder / "metrics.csv").open() as file:
        metrics = list(csv.DictReader(file))
    checkpoint = torch.load(folder / "best.pt", map_location=CPU, weights_only=True)
    if len(metrics) != summary["epochs_run"] or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Epoche incoerenti.")
    return config, summary["artifacts"], metrics, checkpoint


def skip_test(size, batch_size):
    # Come il loader di test consuma un seed e una permutazione. GraphSAGE
    # non usa dropout. Bastano indici fittizi per mantenere lo shuffle successivo.
    loader = torch.utils.data.DataLoader(range(size), batch_size=batch_size,
                                         sampler=BenchmarkSampler(size))
    for _ in loader:
        pass


def replay(model, opt, loaders, metrics, best, folder, batch_size):
    train, val, test_size = loaders
    trace = Trace(model)
    trace.attach(opt)
    resume = folder / "resume.pt"
    with (folder / "steps.csv").open("a+") as steps:
        start = 0
        offset = 0
        if resume.exists():
            state = torch.load(resume, map_location=CPU, weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            start, offset = state["epoch"], state["offset"]
        if steps.tell() < offset:
            raise ValueError("CSV troncato rispetto allo stato salvato.")
        steps.seek(offset)
        steps.truncate()
        for epoch, ref in enumerate(metrics[start:], start + 1):
            trace.rows.clear()
            train_metrics = train_epoch(model, train, opt, CPU)
            skip_test(test_size, batch_size)
            values = train_metrics + evaluate(model, val, CPU)
            keys = ("train_loss", "train_acc", "val_loss", "val_acc")
            if int(ref["epoch"]) != epoch or values != tuple(float(ref[k]) for k in keys):
                raise ValueError(f"Replica divergente all'epoca {epoch}: {values}")
            if epoch == best["epoch"]:
                torch.testing.assert_close(model.state_dict(), best["model"], rtol=0, atol=0)
                torch.testing.assert_close(opt.state_dict(), best["optimizer"], rtol=0, atol=0)
            write_rows(steps, [dict(epoch=epoch, batch=i, **row)
                               for i, row in enumerate(trace.rows, 1)])
            if epoch % 20 == 0 or epoch == len(metrics):
                state = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                             rng=torch.get_rng_state(), epoch=epoch, offset=steps.tell())
                torch.save(state, folder / "resume.tmp")
                (folder / "resume.tmp").replace(resume)
                print(f"Verificate {epoch}/{len(metrics)} epoche", flush=True)
    trace.close()


def run(root, seed, folder):
    start = perf_counter()
    torch.set_num_threads(1)
    cfg, hashes, metrics, best = reference(root, seed)
    env = environment(CPU)
    flags = {k: os.getenv(k) for k in ("ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS",
                                       "MKL_CBWR", "OMP_NUM_THREADS")}
    identity = dict(source=hashes, script=digest(Path(__file__)), flags=flags,
                    machine={k: env[k] for k in ("cpu", "python", "torch", "numpy", "pyg")})
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "diagnostic.json"
    if meta.exists():
        previous = json.loads(meta.read_text())
        if previous["identity"] != identity:
            raise ValueError("Identità diversa. Scegli un'altra directory.")
        if previous["status"] == "COMPLETED":
            for name, sha in previous["files"].items():
                if digest(folder / name) != sha:
                    raise ValueError(f"Output alterato: {name}")
            print(f"Già verificato {folder}")
            return
    elif any(folder.iterdir()):
        raise ValueError(f"Directory non riconosciuta: {folder}")
    record = dict(identity=identity, environment=env, original=cfg, status="RUNNING")
    write_json(meta, record)
    # Cache privata per poter diagnosticare più seed in processi separati.
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy("data/ENZYMES.zip", tmp)
        graphs = load_enzymes(Path(tmp))
    train_ids, val_ids, test_ids = load_splits(len(graphs))[cfg["fold"]]
    size = cfg["batch_size"]
    train, val, _ = make_loaders(graphs, (train_ids, val_ids, []), size, benchmark=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model, opt, _ = build_model("graphsage", "fa", cfg["models"]["graphsage"], CPU,
                                operators="pyg142")
    replay(model, opt, (train, val, len(test_ids)), metrics, best, folder, size)
    model.load_state_dict(best["model"])
    batch = Batch.from_data_list([graphs[i] for i in train_ids])
    with (folder / "probe.csv").open("w") as file:
        write_rows(file, probe(model, batch))
    files = {f: digest(folder / f) for f in ("steps.csv", "probe.csv")}
    record.update(status="COMPLETED", verified_epochs=len(metrics), checkpoint=best["epoch"],
                  files=files, seconds_this_execution=perf_counter() - start)
    write_json(meta, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("results/graphsage-pyg142"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/gradients"))
    parser.add_argument("--seed", type=int, required=True, choices=(21, 22, 23))
    args = parser.parse_args()
    run(args.campaign, args.seed, args.output_dir / f"seed-{args.seed}")
