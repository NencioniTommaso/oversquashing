"""Esecuzione CPU di training indipendenti, con una sola coda per fase."""

import multiprocessing as mp
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch_geometric.data import Data


def _initialize(snapshot, splits, manifest, root, workers, stop, execute):
    # Con spawn ciascun processo ha un interprete distinto. Inizializziamo i
    # dati una volta sola per processo, senza riscrivere la cache di PyG.
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(manifest["threads"])
    graphs = [Data.from_dict(fields) for fields in torch.load(snapshot, weights_only=True)]
    parent = mp.parent_process()

    def stopping():
        return stop.is_set() or not parent.is_alive()

    def run_one(group, candidate, seed):
        if stopping():
            raise KeyboardInterrupt
        split = splits[group[2]]
        return execute(root, manifest, graphs, split, group, candidate, seed,
                       workers=workers, stopping=stopping)

    _worker = run_one


def _run_one(group, candidate, seed):
    # La coda trasmette solo identificatori e iperparametri, mai modelli o pesi.
    return _worker(group, candidate, seed)


@contextmanager
def worker_pool(workers, root, manifest, graphs, splits, execute):
    if workers == 1:
        yield None
        return

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    with TemporaryDirectory(prefix="enzymes-") as tmp:
        # Copia locale di soli tensori e metadati. I processi leggono il file
        # già chiuso, così non servono accessi concorrenti a raw/ e processed/.
        snapshot = Path(tmp) / "graphs.pt"
        torch.save([graph.to_dict() for graph in graphs], snapshot)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=_initialize,
            initargs=(snapshot, splits, manifest, root, workers, stop, execute),
        ) as pool:
            try:
                yield pool
            finally:
                # Si esegue anche per Ctrl+C o un errore in un figlio, prima
                # che l'executor attenda la chiusura dei training in corso.
                stop.set()


def parallel_stage(pool, workers, group, jobs):
    """Mantiene al massimo un lavoro in volo per processo. Prima gli ID più bassi."""
    pending = {}
    queue = iter(jobs)
    while True:
        while len(pending) < workers:
            job = next(queue, None)
            if job is None:
                break
            candidate, seed = job
            future = pool.submit(_run_one, group, candidate, seed)
            pending[future] = candidate["candidate"], seed
        if not pending:
            return
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            yield pending.pop(future), future.result()
