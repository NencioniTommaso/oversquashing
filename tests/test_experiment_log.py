"""Verifiche del registro con cartelle temporanee, senza accedere al test set."""

import csv
import io
import json
import subprocess
import tempfile
import threading
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from experiment_log import (campaign_registries, environment, experiment, logger,
                            rebuild_registry, update_registries, write_json)
from train import main


class ExperimentLogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = json.loads(Path("configs/pilot.json").read_text())
        self.config.update(output_dir=folder.name, device="cpu")
        self.console = io.StringIO()
        self.enterContext(redirect_stdout(self.console))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def rows(self):
        with (self.root / "experiments.csv").open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def test_campaign_refreshes_while_busy_then_joins_before_final_index(self):
        running = threading.Event()
        calls = []

        def refresh(root):
            calls.append(threading.current_thread())
            if len(calls) == 1:
                raise OSError("errore temporaneo")
            update_registries(root)
            if any(row["status"] == "RUNNING" for row in self.rows()):
                running.set()

        errors = io.StringIO()
        with patch("experiment_log.update_registries", refresh), redirect_stderr(errors):
            with campaign_registries(self.root, interval=.01):
                with experiment(self.config, "gin", "base", defer_registry=True) as (folder, _):
                    self.assertTrue(running.wait(timeout=5))
                    self.assertEqual(self.rows()[0]["status"], "RUNNING")
                    self.assertTrue((folder / "experiment.log").is_file())
        self.assertIn("errore temporaneo", errors.getvalue())
        self.assertTrue(all(thread is calls[0] for thread in calls[:-1]))
        self.assertFalse(calls[0].is_alive())
        self.assertIs(calls[-1], threading.current_thread())
        self.assertEqual(self.rows()[0]["status"], "COMPLETED")

    def test_registry_error_does_not_mask_training_error(self):
        errors = io.StringIO()
        with patch("experiment_log.update_registries", side_effect=OSError("indice occupato")), \
                redirect_stderr(errors), self.assertRaisesRegex(ValueError, "training fallito"):
            with campaign_registries(self.root):
                raise ValueError("training fallito")
        self.assertIn("indice occupato", errors.getvalue())

    def test_running_then_completed_and_isolated_handlers(self):
        previous = list(logger.handlers)
        for variant in ("base", "fa"):
            with experiment(self.config, "gin", variant) as (folder, summary):
                states = {row["variant"]: row["status"] for row in self.rows()}
                self.assertEqual(states[variant], "RUNNING")
                logger.debug("privato %s", variant)
                logger.info("pubblico %s", variant)
                summary.update(best_epoch=2, val_acc=0.25, val_loss=1.5)
            self.assertEqual(logger.handlers, previous)
        self.assertNotIn("privato", self.console.getvalue())
        self.assertEqual(self.console.getvalue().count("pubblico"), 2)
        rebuild_registry(self.root)
        self.assertEqual(len(self.rows()), 2)
        for row in self.rows():
            self.assertEqual(row["status"], "COMPLETED")
            self.assertEqual(row["val_acc"], "0.25")
            log = (self.root / row["run_dir"] / "experiment.log").read_text()
            self.assertIn("privato " + row["variant"], log)
            self.assertEqual(log.count("pubblico"), 1)

    def test_training_writes_consistent_files(self):
        # Tre grafi sintetici, uno per insieme. L'indice 2 non entra in fit.
        graphs = [Data(x=torch.ones(2, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                       y=torch.tensor([i])) for i in range(3)]
        args = ["train.py", "--device", "cpu", "--output-dir", str(self.root),
                "--model", "gin", "--variant", "fa", "--epochs", "1", "--no-shuffle-eval"]
        with patch("sys.argv", args), patch("train.load_dataset", return_value=graphs), \
                patch("train.verified_files"), \
                patch("train.load_splits", return_value=[([0], [1], [2])]), \
                patch.object(Path, "read_bytes", return_value=b"synthetic split"):
            main()
        row, = self.rows()
        folder = self.root / row["run_dir"]
        config = json.loads((folder / "config.json").read_text())
        self.assertFalse(config["shuffle_eval"])
        self.assertEqual(row["parameters"], "11838")
        self.assertEqual(row["status"], "COMPLETED")
        self.assertEqual(json.loads((folder / "environment.json").read_text())["device"], "cpu")
        with (folder / "metrics.csv").open() as file:
            epoch, = csv.DictReader(file)
        self.assertEqual(row["val_loss"], epoch["val_loss"])
        best = torch.load(folder / "best.pt", weights_only=True)
        self.assertEqual(best["val_acc"], float(row["val_acc"]))
        log = (folder / "experiment.log").read_text()
        self.assertEqual(log.count("Primo batch"), 2)
        self.assertNotIn("Primo batch", self.console.getvalue())

    def test_failure_and_interruption_propagate(self):
        for exception, status in [(ValueError("errore di prova"), "FAILED"),
                                  (KeyboardInterrupt(), "INTERRUPTED")]:
            with self.assertRaises(type(exception)):
                with experiment(self.config, "gin", "base") as (folder, summary):
                    raise exception
            self.assertEqual(json.loads((folder / "summary.json").read_text())["status"], status)
            log = (folder / "experiment.log").read_text()
            self.assertIn("Traceback", log)
            self.assertIn(type(exception).__name__, log)
        self.assertCountEqual([row["status"] for row in self.rows()], ["FAILED", "INTERRUPTED"])

    def test_global_registry_includes_multiple_campaigns(self):
        with chdir(self.root):
            for campaign in ("pilot", "other"):
                self.config["output_dir"] = f"results/{campaign}"
                with experiment(self.config, "gin", "base"):
                    pass
                with Path(f"results/{campaign}/experiments.csv").open(newline="") as file:
                    self.assertEqual(len(list(csv.DictReader(file))), 1)
            with Path("results/experiments.csv").open(newline="") as file:
                paths = [Path(row["run_dir"]) for row in csv.DictReader(file)]
            self.assertCountEqual([path.parts[0] for path in paths], ["pilot", "other"])

    def test_old_pilot_and_unreadable_summary(self):
        base = self.root / "pilot/ENZYMES/gin/base/fold-0/seed-11"
        old = base / "old"
        old.mkdir(parents=True)
        write_json(old / "config.json", dict(self.config, resolved_device="cpu",
                                            models={"gin": {}}, variants=["base"]))
        write_json(old / "summary.json", {"best_epoch": 1, "val_loss": 2, "val_acc": 0.1})
        damaged = base / "damaged"
        damaged.mkdir()
        (damaged / "summary.json").write_text("{")
        with self.assertLogs(logger, level="WARNING"):
            rebuild_registry(self.root)
        self.assertCountEqual([row["status"] for row in self.rows()], ["COMPLETED", "UNREADABLE"])

    def test_git_is_optional(self):
        with patch.object(subprocess, "check_output", side_effect=FileNotFoundError), \
                self.assertLogs(logger, level="WARNING"):
            info = environment(torch.device("cpu"))
        self.assertIsNone(info["git_commit"])
        self.assertIsNone(info["git_dirty"])

    def test_unavailable_cuda_is_logged_before_loading_data(self):
        args = ["train.py", "--device", "cuda", "--output-dir", str(self.root)]
        with patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False), \
                self.assertRaisesRegex(ValueError, "CUDA"):
            main()
        row, = self.rows()
        self.assertEqual(row["status"], "FAILED")
        self.assertIn("CUDA", row["error"])
        self.assertTrue((self.root / row["run_dir"] / "config.json").is_file())
