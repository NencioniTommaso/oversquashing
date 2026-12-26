"""Controllo CPU di due epoche del candidato 55, senza checkpoint o valutazione sul test."""

import argparse
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from dataset import load_enzymes, load_splits
from protocol import digest, protocol
from seed_study import CANDIDATE, CPU, FOLD, SEEDS, fingerprint, loader, new_model
from seed_study import reference as make_reference
from training import evaluate, train_epoch


EPOCHS = 2
OUTPUT = Path("report/build/seed.csv")


def reference(seed, config, split, *, skip_validation=False):
    return make_reference(seed, config, split, EPOCHS, skip_validation=skip_validation)


def check_draws(grid, split, original):
    """Esempi del report con seed 11. Qui si estraggono solo indici, senza training."""
    initial, orders = original
    mean_state, mean_orders = reference(11, grid[57 - 1], split)
    if (fingerprint(initial.values()) != fingerprint(mean_state.values()) or
            any(not torch.equal(a[0], b[0]) for a, b in zip(orders, mean_orders, strict=True))):
        raise ValueError("I candidati 55 e 57 non hanno più le stesse condizioni iniziali.")
    _, narrow = reference(11, grid[49 - 1], split)
    _, skipped = reference(11, grid[CANDIDATE - 1], split, skip_validation=True)
    if (orders[0][0][0] == narrow[0][0][0] or not torch.equal(orders[0][0], skipped[0][0])
            or torch.equal(orders[1][0], skipped[1][0])):
        raise ValueError("Verificare il consumo del generatore del benchmark.")
    print("Prime posizioni all'epoca 1, ID 55 e 57", orders[0][0][:4].tolist(),
          "e ID 49", narrow[0][0][:4].tolist())
    print("Epoca 2 del 55, con validation", orders[1][0][:4].tolist(),
          "e senza", skipped[1][0][:4].tolist())


def archived_metrics(seed):
    root = (Path("results/graphsage-pyg142") if seed == 11 else
            Path("results/graphsage-fa-replicas") / f"seed-{seed}")
    folder = root / f"ENZYMES/graphsage/fa/fold-{FOLD}/seed-{seed}"
    paths = list(folder.glob(f"*-c{CANDIDATE}-*/metrics.csv"))
    if len(paths) != 1:
        raise ValueError(f"Serve un solo log del candidato {CANDIDATE} in {folder}.")
    with paths[0].open(newline="") as stream:
        reader = csv.DictReader(stream)
        return [next(reader) for _ in range(EPOCHS)]


def check_cell(i, j, refs, config, train, val, history):
    model, optimizer = new_model(config)
    model.load_state_dict(refs[i][0])
    initial = fingerprint(model.state_dict().values())
    size = config["batch_size"]
    for epoch, (order, old_val) in enumerate(refs[j][1], start=1):
        # La stessa permutazione di validation per tutte le celle della stessa epoca.
        common_val = refs[11][1][epoch - 1][1]
        train_loss, train_acc = train_epoch(model, loader(train, order, size), optimizer, CPU)
        val_loss, val_acc = evaluate(model, loader(val, common_val, size), CPU)
        if i == j and history:
            # Solo per la verifica dei log si rilegge la validation nell'ordine storico.
            historical = evaluate(model, loader(val, old_val, size), CPU)
            row = history[i][epoch - 1]
            fields = ("train_loss", "train_acc", "val_loss", "val_acc")
            if (train_loss, train_acc, *historical) != tuple(float(row[k]) for k in fields):
                raise ValueError(f"Metriche diverse dal log al seed {i}, epoca {epoch}.")
        yield dict(init=i, order=j, epoch=epoch, init_sha256=initial,
                   train_sha256=fingerprint([order]), val_sha256=fingerprint([common_val]),
                   train_loss=train_loss, train_acc=train_acc, val_loss=val_loss, val_acc=val_acc)


def verify_controls(rows):
    for epoch in range(1, EPOCHS + 1):
        block = [row for row in rows if row["epoch"] == epoch]
        if sorted((r["init"], r["order"]) for r in block) != list(product(SEEDS, repeat=2)):
            raise ValueError(f"Griglia incompleta o duplicata, epoca {epoch}.")
        for key, factor in (("init_sha256", "init"), ("train_sha256", "order"), ("val_sha256", None)):
            groups = {(r.get(factor), r[key]) for r in block}
            expected = len(SEEDS) if factor else 1
            if len(groups) != expected or len({r[key] for r in block}) != expected:
                raise ValueError(f"Controllo fallito per {key}, epoca {epoch}.")
    for seed in SEEDS:
        orders = {r["train_sha256"] for r in rows if r["order"] == seed}
        if len(orders) != EPOCHS:
            raise ValueError(f"Permutazione di training ripetuta per il seed {seed}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confronta-log", action="store_true", help="Verifica anche le tre diagonali archiviate.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = protocol()
    for name, checksum in spec["sha256"].items():
        if digest(Path("data") / name) != checksum:
            raise ValueError(f"Dati diversi dal benchmark in {name}.")
    config = spec["graphsage"][CANDIDATE - 1]
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "ENZYMES.zip").symlink_to(Path("data/ENZYMES.zip").resolve())
        graphs = load_enzymes(Path(tmp))
    split = load_splits(len(graphs))[FOLD]
    train, val = ([graphs[k] for k in ids] for ids in split[:2])
    refs = {s: reference(s, config, split) for s in SEEDS}
    check_draws(spec["graphsage"], split, refs[11])
    history = {s: archived_metrics(s) for s in SEEDS} if args.confronta_log else {}
    rows = []
    for i, j in product(SEEDS, repeat=2):
        rows.extend(check_cell(i, j, refs, config, train, val, history))
        print(f"Pesi {i}, ordine {j}, loss di training alla seconda epoca {rows[-1]['train_loss']:.4f}")
    verify_controls(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if history:
        print("Le quattro metriche coincidono con i log originali per 3 seed × 2 epoche.")
    print(f"Controlli superati, {len(rows)} righe in {OUTPUT}.")


if __name__ == "__main__":
    main()
