"""Training e validation. Il test set resta fuori dalla selezione del modello."""

import csv
import logging
import math
from time import perf_counter

import torch
from torch.nn import functional as F

logger = logging.getLogger("oversquashing")


def _run_epoch(model, loader, device, optimizer=None):
    """Esegue un passaggio sui grafi. Solo il training riceve un optimizer."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0

    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader):
            # Usiamo il primo batch già estratto. Un altro iter(loader) altererebbe lo shuffle.
            if index == 0:
                logger.debug("Primo batch %s | grafi %d | x %s | edge_index %s | y %s",
                             "train" if training else "validation", batch.num_graphs,
                             tuple(batch.x.shape), tuple(batch.edge_index.shape), tuple(batch.y.shape))
            batch = batch.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(batch)
            loss = F.cross_entropy(logits, batch.y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss non finita.")

            if training:
                loss.backward()
                optimizer.step()

            # La loss è una media sul batch. L'ultimo batch può essere più piccolo.
            total_loss += loss.item() * batch.num_graphs
            correct += (logits.argmax(dim=1) == batch.y).sum().item()
            count += batch.num_graphs

    return total_loss / count, correct / count


def train_epoch(model, loader, optimizer, device):
    return _run_epoch(model, loader, device, optimizer)


def evaluate(model, loader, device):
    return _run_epoch(model, loader, device)


def load_checkpoint(model, path, device):
    """Ripristina pesi e statistiche di BatchNorm per la valutazione."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return checkpoint


def fit(model, train_loader, val_loader, optimizer, device, run_dir,
        *, epochs, patience, scheduler=None):
    """Allena il modello e lo riporta all'epoca con validation loss minima."""
    if epochs < 1 or patience < 1:
        raise ValueError("Epoche e patience devono essere positive.")

    best_loss = math.inf
    best_path = run_dir / "best.pt"
    columns = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]

    with (run_dir / "metrics.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for epoch in range(1, epochs + 1):
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, device)
            seconds = perf_counter() - start
            if scheduler is not None:
                scheduler.step()

            writer.writerow([epoch, lr, train_loss, train_acc, val_loss, val_acc, seconds])
            file.flush()
            message = (f"Epoca {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.2%}"
                       f" | val loss {val_loss:.4f} acc {val_acc:.2%}")
            if logger.handlers:
                logger.info("%s | lr %g | %.3f s", message, lr, seconds)
            else:
                print(message)  # fit può essere chiamata da sola nel notebook 05.
            next_lr = optimizer.param_groups[0]["lr"]
            if next_lr != lr:
                logger.info("Scheduler | lr %g → %g", lr, next_lr)

            # Come nel benchmark, a parità di loss vince l'epoca più recente.
            if val_loss <= best_loss:
                best_loss = val_loss
                best_epoch = epoch
                checkpoint = {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                }
                # Sostituiamo il file precedente solo dopo una scrittura completa.
                temp_path = run_dir / "best.tmp"
                torch.save(checkpoint, temp_path)
                temp_path.replace(best_path)
                logger.info("Salvato best.pt | epoca %d | val loss %.6f", epoch, val_loss)

            if epoch - best_epoch >= patience:
                logger.info("Early stopping | epoca %d | patience %d", epoch, patience)
                break

    best = load_checkpoint(model, best_path, device)
    return {
        "epochs_run": epoch,
        "early_stopped": epoch - best_epoch >= patience,
        "best_epoch": best["epoch"],
        "val_loss": best["val_loss"],
        "val_acc": best["val_acc"],
    }
