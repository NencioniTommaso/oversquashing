"""Confronto CPU con i due sorgenti ufficiali di Alon e Yahav (README, verifica FA)."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn.resolver import aggregation_resolver
from torch_geometric.utils import dense_to_sparse

from campaign_store import compatible_sources, completed_runs, new_manifest, read_manifest
from dataset import load_enzymes, load_splits
from models.fa import fully_adjacent_edges
from protocol import protocol
from train import build_model


# File originali di tech-srl/bottleneck, commit bfe83b4, gnn-comparison.
SHA256 = {
    "GIN": "a852a5aee4c652db764c2542b1e2e810e7b231843309c85340403dccca1f5eef",
    "GraphSAGE": "32fd36e9d7dd5cb82a6a4cb02f24e5932ab9942169b948ecda577de5ec0c0efe",
}


def reference_scatter(name, src, index, dim, dim_size):
    """Sostituto CPU della vecchia estensione compilata, solo per piccoli grafi."""
    if dim != 0:
        raise ValueError("Il benchmark storico aggrega lungo l'asse delle righe.")
    if name == "max":
        # Riferimento indipendente da first_max. torch.max(dim=...) seleziona
        # il primo indice. SAGE e il pooling qui hanno sempre gruppi non vuoti.
        rows = [src[index == i].max(dim=0).values for i in range(dim_size)]
        values = torch.stack(rows)
        return values.masked_fill(values < -10000, 0)
    # torch_scatter 2.0.4 usa scatter_add_ anche per costruire la media.
    result = src.new_zeros(dim_size, src.size(1))
    result.scatter_add_(0, index[:, None].expand_as(src), src)
    if name == "mean":
        count = torch.bincount(index, minlength=dim_size).clamp_min(1)
        result = result / count[:, None]
    elif name != "add":
        raise ValueError(name)
    return result


def historical_reference(folder):
    """Carica le funzioni del tag PyG 1.4.2 senza sostituire la PyG della venv."""
    names = ("num_nodes", "loop", "sparse", "inits", "message_passing",
             "sage_conv", "gin_conv", "glob")
    sources = [(folder / f"{name}.py").read_bytes() for name in names]
    # Verifica di ciascun confine di file oltre al contenuto.
    digest = hashlib.sha256(b"\0".join(sources)).hexdigest()
    if digest != "45c2775ee3d73d4eaa057922498ad9909ae46d4e7d0b3a259e0c72998600c4c1":
        raise ValueError("Sorgenti diversi dal tag PyG 1.4.2 previsto")
    namespace = {"__name__": "pyg142_reference", "scatter_": reference_scatter}
    for name, source in zip(names, sources, strict=True):
        # I simboli importati dal resto di PyG sono già nel namespace comune.
        lines = source.decode().splitlines()
        code = "\n".join(line for line in lines if not line.startswith(("from .", "from torch_geometric")))
        exec(compile(code, f"pyg142/{name}.py", "exec"), namespace)
    return namespace


def reference_class(folder, name, historical=None):
    """Eseguiamo solo i due file verificati, senza installare l'intero fork."""
    path = folder / f"{name}.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256[name]:
        raise ValueError(f"{path} diverso dal file ufficiale previsto")
    # GIN importa SelfAttention senza usarla. Non serve per questo forward.
    code = source.decode().replace("from models.graph_classifiers.self_attention import SelfAttention", "")
    namespace = {"__name__": "reference"}
    exec(compile(code, str(path), "exec"), namespace)
    if historical is not None:
        for symbol in ("SAGEConv", "GINConv", "global_max_pool", "global_add_pool", "global_mean_pool"):
            namespace[symbol] = historical[symbol]
        namespace["torch_geometric"] = SimpleNamespace(utils=SimpleNamespace(
            dense_to_sparse=historical["dense_to_sparse"]))
    return namespace[name]


def config(name, params, variant):
    settings = dict(params, last_layer_fa=variant == "fa")
    if name == "gin":
        settings["aggregation"] = params["pooling"]
        settings["hidden_units"] = [params["hidden_dim"]] * params["num_layers"]
    else:
        settings["dim_embedding"] = params["hidden_dim"]
    return settings


def check_batch(batch):
    # L'uguaglianza è simmetrica. Controlliamo anche ordine e molteplicità.
    mask = torch.eq(batch.unsqueeze(0), batch.unsqueeze(-1)).int()
    edges, _ = dense_to_sparse(mask)
    torch.testing.assert_close(fully_adjacent_edges(batch), edges, atol=0, rtol=0)


def forward_backward(model, layers, data, seed=23):
    # Un nuovo input foglia evita che il secondo backward accumuli il primo.
    data = data.clone()
    data.x.requires_grad_()
    seen = []
    hooks = [layer.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
             for layer in layers]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)  # stesse maschere di dropout, anche nella prima testa in eval
    logits = model(data)
    for hook in hooks:
        hook.remove()
    torch.nn.functional.cross_entropy(logits, data.y).backward()
    return seen, logits.detach(), data.x.grad


def adapt_aggregation(original):
    # Stessa risoluzione di aggr usata dal costruttore di MessagePassing in PyG 2.7.
    # Pesi e forward FA del fork rimangono invariati.
    for layer in original.layers:
        layer.aggr_module = aggregation_resolver(layer.aggr)


def compare(name, reference, params, variant, data, operators="modern", second_batch=None):
    torch.manual_seed(11)
    local, optimizer, _ = build_model(name, variant, params, torch.device("cpu"), operators=operators)
    torch.manual_seed(11)
    with redirect_stdout(StringIO()):
        original = reference(21, 6, config(name, params, variant))

    # Abbiniamo i moduli per ruolo. In GIN le MLP del fork sono registrate
    # anche sotto nns, ma sono le stesse istanze contenute nelle convoluzioni.
    if name == "gin":
        layers = original.convs
        pairs = [(local.encoder, original.first_h), (local.heads, original.linears)]
    else:
        layers = original.layers
        pairs = [(local.fc1, original.fc1), (local.fc2, original.fc2)]
        if params["aggregation"] == "max":
            pairs.append((local.fc_max, original.fc_max))
    pairs.append((local.convs, layers))

    # Prima controlliamo il fork letterale. Con PyG 2.7 assegnare conv.aggr
    # dopo la costruzione lascia aggr_module impostato a MeanAggregation.
    if operators == "modern" and name == "graphsage" and params["aggregation"] != "mean":
        local.eval()
        original.eval()
        with torch.no_grad():
            if torch.equal(local(data), original(data)):
                raise AssertionError("Il controllo negativo non distingue le aggregazioni")
        adapt_aggregation(original)

    # La prova ordinaria non aggiorna i pesi. In quella con Adam i due batch
    # appartengono alla stessa epoca, quindi lo scheduler non avanza.
    update = second_batch is not None
    if update:
        reference_optimizer = torch.optim.Adam(original.parameters(), lr=params["learning_rate"])
        trials = [(True, data, 230), (True, second_batch, 231)]
    else:
        trials = [(True, data, 23), (False, data, 23)]
    for training, batch, seed in trials:
        local.train(training)
        original.train(training)
        left = forward_backward(local, local.convs, batch, seed)
        right = forward_backward(original, layers, batch, seed)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        if update:
            optimizer.step()
            reference_optimizer.step()
        for ours, theirs in pairs:
            torch.testing.assert_close(ours.state_dict(), theirs.state_dict(), rtol=0, atol=0)
            for p, q in zip(ours.parameters(), theirs.parameters(), strict=True):
                if p.grad is None or q.grad is None:
                    raise AssertionError("Gradiente mancante")
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                if update:
                    torch.testing.assert_close(optimizer.state[p], reference_optimizer.state[q],
                                               rtol=0, atol=0)


@torch.no_grad()
def check_campaign(root, reference):
    """Rileggi solo la campagna completa. Nessun aggiornamento o nuova selezione."""
    manifest = read_manifest(root)
    current = new_manifest(torch.device("cpu"), 1)
    if manifest.get("operators", "modern") != "modern" or not compatible_sources(manifest, current):
        raise ValueError("Questa verifica richiede la campagna moderna e sorgenti compatibili.")
    for field in ("protocol", "data"):
        if manifest[field] != current[field]:
            raise ValueError(f"{field} diverso dalla campagna")
    done = completed_runs(root, manifest)
    graphs = load_enzymes()
    splits = load_splits(len(graphs))
    for size in (32, 128):
        for start in range(0, len(graphs), size):
            check_batch(Batch.from_data_list(graphs[start:start + size]).batch)

    counts = Counter()
    for path in root.glob("ENZYMES/graphsage/*/fold-*/seed-*/*/summary.json"):
        row = json.loads(path.read_text())
        if row["stage"] != "assessment" or row["status"] != "COMPLETED":
            continue
        variant, fold = row["variant"], row["fold"]
        params = manifest["protocol"]["graphsage"][row["candidate"] - 1]["params"]
        local, _, _ = build_model("graphsage", variant, params, torch.device("cpu"))
        with redirect_stdout(StringIO()):
            original = reference(21, 6, config("graphsage", params, variant))
        checkpoint = torch.load(path.with_name("best.pt"), map_location="cpu", weights_only=True)
        state = checkpoint["model"]
        local.load_state_dict(state)
        # Le convoluzioni hanno nomi diversi ma gli stessi tensori.
        original.load_state_dict({k.replace("convs.", "layers."): v for k, v in state.items()})
        data = Batch.from_data_list([graphs[i] for i in splits[fold][2]])
        logits = local.eval()(data)
        literal = original.eval()(data)
        counts[variant, params["aggregation"], torch.equal(logits, literal)] += 1
        if params["aggregation"] != "mean":
            adapt_aggregation(original)
        torch.testing.assert_close(logits, original(data), atol=0, rtol=0)
        # L'accuracy salvata è una media pesata di batch. Confrontiamo il numero
        # intero di grafi classificati correttamente per evitare arrotondamenti.
        correct = (logits.argmax(dim=1) == data.y).sum().item()
        if correct != round(row["test_acc"] * data.num_graphs):
            raise AssertionError(f"Accuracy diversa in {path}")
    expected = 2 * len(splits) * len(manifest["protocol"]["final_seeds"])
    if sum(counts.values()) != expected:
        raise ValueError("Campagna GraphSAGE incompleta")
    print(sum(len(v) for v in done.values()), "run verificati,", expected, "checkpoint finali")
    print("Variante, aggregazione, logits identici prima dell'adattamento", dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory con GraphSAGE.py e GIN.py ufficiali")
    parser.add_argument("--campaign", type=Path, help="campagna GraphSAGE completa con checkpoint")
    parser.add_argument("--pyg142-dir", type=Path, help="otto sorgenti del tag PyG 1.4.2")
    parser.add_argument("--train-batch", action="store_true",
                        help="Ripeti i confronti sui primi quattro grafi di training del fold 0.")
    parser.add_argument("--adam", action="store_true",
                        help="Due aggiornamenti per 18 casi storici sui dati di training.")
    args = parser.parse_args()
    if args.adam and not args.pyg142_dir:
        parser.error("--adam richiede --pyg142-dir.")
    if args.campaign and args.pyg142_dir:
        parser.error("--campaign verifica solo i checkpoint moderni di logos.")
    historical = historical_reference(args.pyg142_dir) if args.pyg142_dir else None
    operators = "pyg142" if historical else "modern"
    print("Riferimento:", operators)
    torch.set_num_threads(1)
    torch.manual_seed(21)
    # Il nodo 0 ha due vicini per distinguere add, max e mean. Ci sono anche nodi isolati.
    graphs = [Data(x=torch.randn(n, 21), edge_index=torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]),
                   y=torch.tensor([i])) for i, n in enumerate((3, 5))]
    graphs.append(Data(x=torch.randn(1, 21), edge_index=torch.empty(2, 0, dtype=torch.long),
                       y=torch.tensor([2])))
    data = Batch.from_data_list(graphs)
    check_batch(data.batch)
    batches = {"sintetico": data}
    if args.train_batch or args.adam:
        enzymes = load_enzymes()
        training = load_splits(len(enzymes))[0][0]
    if args.train_batch:
        batches["ENZYMES train"] = Batch.from_data_list([enzymes[i] for i in training[:4]])
    spec = protocol()
    for title in SHA256:
        ref = reference_class(args.folder, title, historical)
        name = title.lower()
        for variant in ("base", "fa"):
            for label, batch in batches.items():
                for candidate in spec[name]:
                    compare(name, ref, candidate["params"], variant, batch, operators)
                print(label, title, variant, len(spec[name]), "candidati verificati in train ed eval")
            if args.adam:
                # Sono inclusi add/max/mean, profondità diverse e batch da 32 e 128.
                ids = [1, 18, 65, 123] if name == "gin" else [1, 2, 3, 11, 12]
                for number in ids:
                    candidate = spec[name][number - 1]
                    n = candidate["batch_size"]
                    first = Batch.from_data_list([enzymes[i] for i in training[:n]])
                    second = Batch.from_data_list([enzymes[i] for i in training[n:2*n]])
                    compare(name, ref, candidate["params"], variant, first, operators, second)
                    print("Adam", title, variant, number, "batch", n, "due passi verificati")
    if historical is None:
        print("GraphSAGE add/max verificati dopo adattamento di aggr_module per PyG 2.7.")
    if args.campaign:
        check_campaign(args.campaign, reference_class(args.folder, "GraphSAGE"))


if __name__ == "__main__":
    main()
