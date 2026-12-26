"""Esegue uno o più esperimenti su un fold di ENZYMES o NCI1."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from dataset import load_dataset, load_splits, make_loaders
from experiment_log import environment, experiment, logger, write_json
from models import GIN, GraphSAGE
from protocol import DATASETS, OPERATORS, default_operators, protocol, verified_files
from training import fit


def resolve_device(request):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA richiesta ma non disponibile. Usa --device cpu o auto.")
    if request not in ("cpu", "cuda"):
        raise ValueError("Device ammessi: auto, cpu, cuda.")
    return torch.device(request)


def read_config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=["gin", "graphsage"])
    parser.add_argument("--variant", choices=["base", "fa"])
    parser.add_argument("--operators", choices=OPERATORS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir")
    parser.add_argument("--shuffle-eval", action=argparse.BooleanOptionalAction,
                        help="Shuffle di validation e test. Il training è sempre shuffled.")
    for option in ("fold", "seed", "batch-size", "epochs", "patience", "threads"):
        parser.add_argument("--" + option, type=int)

    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if "campaign_id" in config:
        parser.error("Per riprendere una campagna usa campaign.py --resume.")
    # I file del primo pilot non avevano questo campo e usavano ordine fisso in eval.
    config.setdefault("shuffle_eval", False)
    for key, value in vars(args).items():
        if value is not None and key not in ("config", "model", "variant"):
            config[key] = value
    if config["dataset"] not in DATASETS or not 0 <= config["fold"] < 10:
        parser.error("Serve ENZYMES o NCI1 con fold da 0 a 9.")
    config.setdefault("operators", default_operators(config["dataset"]))
    if config["operators"] not in OPERATORS:
        parser.error("Operatori sconosciuti nel file di configurazione.")
    if config["output_dir"] == "results/pilot" and not args.output_dir:
        if config["dataset"] == "NCI1":
            config["output_dir"] += "-nci1"
        if config["operators"] == "pyg142":
            config["output_dir"] += "-pyg142"
    if args.model:
        config["models"] = {args.model: config["models"][args.model]}
    if args.variant:
        config["variants"] = [args.variant]

    if not isinstance(config["shuffle_eval"], bool):
        parser.error("shuffle_eval deve essere un booleano JSON.")
    for key in ("batch_size", "epochs", "patience", "threads"):
        if config[key] < 1:
            parser.error(f"{key} deve essere positivo.")
    return config


def build_model(name, variant, params, device, *, operators="modern", dataset="ENZYMES"):
    """Separa gli argomenti dell'architettura da quelli dell'ottimizzazione."""
    if name not in ("gin", "graphsage") or variant not in ("base", "fa"):
        raise ValueError("Modello o variante sconosciuti.")
    options = params.copy()
    lr = options.pop("learning_rate")
    if name == "gin":
        step_size = options.pop("step_size")
        gamma = options.pop("gamma")

    architecture = GIN if name == "gin" else GraphSAGE
    info = DATASETS[dataset]
    model = architecture(input_dim=info.features, output_dim=info.classes, use_fa=variant == "fa",
                         operators=operators, **options)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    scheduler = None
    if name == "gin":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)
    return model, optimizer, scheduler


def prepare_run(config, name, variant, run_dir, summary):
    """Registra la richiesta anche se mancano il device o i file del dataset."""
    metadata = {
        **config, "models": {name: config["models"][name]}, "variants": [variant],
        "optimizer": "Adam", "weight_decay": 0, "loss": "cross_entropy",
    }
    write_json(run_dir / "config.json", metadata)
    device = resolve_device(config["device"])
    info = environment(device)
    write_json(run_dir / "environment.json", info)
    summary.update(device=str(device), git_commit=info["git_commit"], git_dirty=info["git_dirty"])

    # Manteniamo i campi dei pilot precedenti. "auto" è la richiesta, "cpu" o "cuda" l'esito.
    metadata.update(info, device=config["device"], resolved_device=str(device))
    split_path = Path("data/splits") / f"{config['dataset']}_splits.json"
    metadata["split_sha256"] = hashlib.sha256(split_path.read_bytes()).hexdigest()
    write_json(run_dir / "config.json", metadata)
    logger.debug("Configurazione %s", json.dumps(metadata, ensure_ascii=False))
    return device


def run(config, graphs, split, name, variant, device, run_dir, summary, *, stopping=None):
    # Anche un processo già usato per un altro candidato riparte da questi seed.
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    params = config["models"][name]
    model, optimizer, scheduler = build_model(name, variant, params, device, dataset=config["dataset"],
                                               operators=config.get("operators", "modern"))
    train_loader, val_loader, test_loader = make_loaders(
        graphs, split, config["batch_size"], shuffle_eval=config["shuffle_eval"],
        benchmark="campaign_id" in config,
    )
    summary["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("%s | %s %s | fold %d | seed %d | %s | %d parametri addestrabili",
                config["dataset"], name, variant, config["fold"], seed, device, summary["parameters"])
    logger.info("Grafi train/validation/test %d/%d/%d | batch %d | shuffle train=True eval=%s",
                len(split[0]), len(split[1]), len(split[2]), config["batch_size"], config["shuffle_eval"])
    logger.info("Adam | lr %g | scheduler %s | epoche %d | patience %d",
                params["learning_rate"], type(scheduler).__name__ if scheduler else "assente",
                config["epochs"], config["patience"])
    logger.debug("Modello %s", model)
    if "campaign_id" in config:
        logger.info("Fase %s | configurazione %d | criterio %s",
                    config["stage"], config["candidate"], config["monitor"])

    try:
        result = fit(model, train_loader, val_loader, optimizer, device, run_dir,
                     epochs=config["epochs"], patience=config["patience"], scheduler=scheduler,
                     monitor=config.get("monitor", "val_loss"), stopping=stopping,
                     test_loader=test_loader if "campaign_id" in config and config["stage"] == "assessment" else None)
        summary.update(result)
        logger.info("Ripristinata epoca %d | val loss %.6f | val acc %.2f%%",
                    result["best_epoch"], result["val_loss"], 100 * result["val_acc"])
    finally:
        if device.type == "cuda":
            summary["peak_gpu_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
            logger.info("Picco allocato su GPU %.1f MiB", summary["peak_gpu_mib"])


def main():
    config = read_config()
    torch.set_num_threads(config["threads"])
    graphs = None
    for name in config["models"]:
        for variant in config["variants"]:
            with experiment(config, name, variant) as (run_dir, summary):
                device = prepare_run(config, name, variant, run_dir, summary)
                if graphs is None:
                    dataset = config["dataset"]
                    verified_files(protocol(dataset))
                    graphs = load_dataset(dataset, force_reload=True)
                    split = load_splits(len(graphs), dataset=dataset)[config["fold"]]
                run(config, graphs, split, name, variant, device, run_dir, summary)


if __name__ == "__main__":
    main()
