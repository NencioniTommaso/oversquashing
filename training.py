"""Solo la validation decide il checkpoint. Il test è opzionale nei run finali."""

import csv
import logging
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from dataset import BenchmarkSampler

logger = logging.getLogger("oversquashing")


def _run_epoch(model, loader, device, optimizer=None, *, phase="validation"):
    """Esegue un passaggio sui grafi. Solo il training riceve un optimizer."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    benchmark = isinstance(loader.sampler, BenchmarkSampler)

    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader):
            # Usiamo il primo batch già estratto. Un altro iter(loader) altererebbe lo shuffle.
            if index == 0:
                logger.debug("Primo batch %s | grafi %d | x %s | edge_index %s | y %s",
                             "train" if training else phase, batch.num_graphs,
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
            hits = (logits.argmax(dim=1) == batch.y).sum()
            if benchmark:
                # Il fork arrotonda in float32 la percentuale di ogni batch prima
                # di pesarla. Anche uno scarto piccolo può cambiare un pareggio.
                correct += (100. * hits.float() / batch.num_graphs).item() * batch.num_graphs
            else:
                correct += hits.item()
            count += batch.num_graphs

    accuracy = correct / count
    return total_loss / count, accuracy / 100 if benchmark else accuracy


def train_epoch(model, loader, optimizer, device):
    return _run_epoch(model, loader, device, optimizer)


def evaluate(model, loader, device):
    return _run_epoch(model, loader, device)


def load_checkpoint(model, path, device):
    """Ripristina pesi e statistiche di BatchNorm per la valutazione."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # GIN conserva le stesse chiavi per le due semantiche. Verificare solo
    # le dimensioni dei pesi consentirebbe di valutare il modello sbagliato.
    if checkpoint.get("operators", "modern") != getattr(model, "operators", "modern"):
        raise ValueError("Operatori del checkpoint incompatibili con il modello.")
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return checkpoint


def fit(model, train_loader, val_loader, optimizer, device, run_dir,
        *, epochs, patience, scheduler=None, monitor="val_loss", test_loader=None, stopping=None):
    """Selezione su validation. Solo l'assessment riceve il loader di test."""
    if epochs < 1 or patience < 1:
        raise ValueError("Epoche e patience devono essere positive.")

    if monitor not in ("val_loss", "val_acc"):
        raise ValueError("Il criterio deve essere val_loss o val_acc.")
    best_score = -math.inf
    best_path = run_dir / "best.pt"
    columns = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]

    with (run_dir / "metrics.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for epoch in range(1, epochs + 1):
            # Interrompiamo solo fra due epoche, a checkpoint e CSV già chiusi
            # o aggiornati. Il gestore del run registrerà INTERRUPTED.
            if stopping is not None and stopping():
                raise KeyboardInterrupt
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
            if scheduler is not None:
                scheduler.step()
            # Ordine del NetWrapper pubblico. Con lo shuffle e il dropout di GIN
            # cambiare l'ordine cambierebbe la sequenza dei numeri casuali.
            if test_loader is not None:
                test_loss, test_acc = _run_epoch(model, test_loader, device, phase="test")
            val_loss, val_acc = evaluate(model, val_loader, device)
            seconds = perf_counter() - start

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

            # Massimizzare -loss equivale a minimizzare la loss. A parità vince l'ultima epoca.
            score = val_acc if monitor == "val_acc" else -val_loss
            if score >= best_score:
                best_score = score
                best_epoch = epoch
                checkpoint = {
                    "epoch": epoch, "operators": getattr(model, "operators", "modern"),
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                }
                if test_loader is not None:
                    # Conserviamo la misura di questa epoca. Un altro forward
                    # dopo il ripristino potrebbe usare una maschera diversa.
                    checkpoint.update(test_loss=test_loss, test_acc=test_acc)
                # Sostituiamo il file precedente solo dopo una scrittura completa.
                temp_path = run_dir / "best.tmp"
                torch.save(checkpoint, temp_path)
                temp_path.replace(best_path)
                logger.info("Salvato best.pt | epoca %d | val loss %.6f", epoch, val_loss)

            if epoch - best_epoch >= patience:
                logger.info("Early stopping | epoca %d | patience %d", epoch, patience)
                break

    best = load_checkpoint(model, best_path, device)
    result = {
        "epochs_run": epoch,
        "early_stopped": epoch - best_epoch >= patience,
        "best_epoch": best["epoch"],
        "train_acc": best["train_acc"],
        "train_loss": best["train_loss"],
        "val_loss": best["val_loss"],
        "val_acc": best["val_acc"],
    }
    if test_loader is not None:
        result.update(test_loss=best["test_loss"], test_acc=best["test_acc"])
    return result
