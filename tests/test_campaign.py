"""Verifica della campagna su dati sintetici. Nessuna valutazione sul test ENZYMES."""

import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import campaign
import experiment_log
import summarize
from campaign_store import completed_runs, read_manifest, resume_manifest
from dataset import BenchmarkSampler
from models import GIN
from protocol import digest, groups, protocol, winner
from training import fit


class ProtocolTests(unittest.TestCase):
    def test_entire_schedule_without_training(self):
        # Simuliamo punteggi identici per forzare un pareggio su tutte le griglie.
        spec = protocol()
        scope = list(groups(spec))
        done = {}

        def fake_run(root, manifest, graphs, split, group, candidate, seed, *, defer_registry):
            self.assertTrue(defer_registry)
            final = seed in spec["final_seeds"]
            row = dict(stage="assessment" if final else "selection", candidate=candidate["candidate"],
                       val_acc=.5, best_epoch=1, train_acc=.7)
            if final:
                self.assertEqual(candidate, spec[group[0]][-1])
                row["test_acc"] = .5
            return row

        split = (range(486), range(486, 540), range(540, 600))
        with tempfile.TemporaryDirectory() as folder, patch("campaign.load_dataset", return_value=[]), \
                patch("campaign.load_splits", return_value=[split] * 10), \
                patch("campaign.execute", side_effect=fake_run) as execute, \
                patch("campaign.report", return_value=1):
            args = Namespace(output_dir=Path(folder), selection_only=False, max_runs=None, workers=1)
            manifest = dict(protocol=spec, threads=torch.get_num_threads(), campaign_id="simulation")
            campaign.launch(args, manifest, scope, done)
            campaign.launch(args, manifest, scope, done)
            self.assertEqual(execute.call_count, 4120)
            self.assertEqual(len(list(Path(folder).rglob("*.json"))), 40)
        result = summarize.summarize(spec, done)
        self.assertEqual(len(result["folds"]), 40)
        self.assertEqual(len(result["series"]), 4)

    def test_grid_size_and_ties(self):
        spec = protocol()
        self.assertEqual(len(spec["gin"]), 128)
        self.assertEqual(len(spec["graphsage"]), 72)
        self.assertEqual(sum(len(spec[m]) + 3 for m, _, _ in groups(spec)), 4120)
        self.assertEqual(spec["gin"][0]["monitor"], "val_acc")
        self.assertEqual(spec["gin"][-1]["monitor"], "val_loss")
        for model in ("gin", "graphsage"):
            unique = {json.dumps({k: v for k, v in c.items() if k != "candidate"}, sort_keys=True)
                      for c in spec[model]}
            self.assertEqual(len(unique), len(spec[model]))
        rows = [dict(candidate=i, val_acc=v) for i, v in [(8, .4), (7, .4), (9, .2)]]
        self.assertEqual(winner(rows)["candidate"], 8)

    def test_sampler_and_dropout(self):
        torch.manual_seed(17)
        expected = torch.randperm(30).tolist()
        torch.manual_seed(17)
        self.assertEqual(list(BenchmarkSampler(30)), expected)
        model = GIN(3, 5, 6, num_layers=1, dropout=.5, benchmark_dropout=True).eval()
        graph = Data(x=torch.ones(8, 3), batch=torch.arange(8),
                     edge_index=torch.empty((2, 0), dtype=torch.long))
        h = model.encoder(graph.x)
        last = model.heads[1](model.convs[0](h, graph.edge_index))
        torch.manual_seed(42)
        expected = torch.nn.functional.dropout(model.heads[0](h), p=.5) + last
        torch.manual_seed(42)
        torch.testing.assert_close(model(graph), expected)

    def test_test_never_selects_checkpoint(self):
        # La miglior accuracy di test è all'epoca 1, la miglior loss di validation
        # all'epoca 3. Vince l'ultima parità in validation accuracy, cioè l'epoca 2.
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        scores = iter([(1., .9), (2., .7), (1., .1), (3., .7), (1., .8), (.2, .5)])
        order = []

        def observe(model, loader, device, **kwargs):
            order.append(loader)
            return next(scores)

        with tempfile.TemporaryDirectory() as tmp, patch("training._run_epoch", observe), \
                patch("training.train_epoch", return_value=(1., .3)), self.assertLogs("oversquashing"):
            result = fit(model, "train", "val", optimizer, torch.device("cpu"), Path(tmp),
                         epochs=5, patience=1, monitor="val_acc", test_loader="test")
        self.assertEqual(order, ["test", "val"] * 3)
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(result["test_acc"], .1)

    def test_mean_and_population_std_across_ten_folds(self):
        spec = protocol()
        spec["gin"] = spec["gin"][:1]
        done = {}
        for group in groups(spec, "gin"):
            _, variant, fold = group
            records = {(1, 11): dict(stage="selection", candidate=1, val_acc=.6)}
            for i, seed in enumerate(spec["final_seeds"]):
                score = (.2 if fold < 5 else .4) + .1*i + (.05 if variant == "fa" else 0)
                records[1, seed] = dict(stage="assessment", candidate=1, test_acc=score, train_acc=.9)
            done[group] = records
        result = summarize.summarize(spec, done, "gin")
        self.assertAlmostEqual(result["series"][0]["test_mean_pct"], 40.)
        self.assertAlmostEqual(result["series"][0]["test_std_pct"], 10.)
        self.assertAlmostEqual(result["fa_minus_base"]["gin"]["mean_pp"], 5.)
        del done["gin", "fa", 9][1, 22]
        with self.assertRaisesRegex(ValueError, "incompleta"):
            summarize.summarize(spec, done, "gin")


class CampaignTests(unittest.TestCase):
    def setUp(self):
        # Usiamo il codice di produzione con un fold, due candidati e una sola
        # epoca. La sostituzione è locale al test, senza flag riduttivi nella CLI.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path("results/benchmark")
        spec = protocol()
        spec.update(folds=1, epochs=1)
        for key in spec["sha256"]:
            path = Path("data") / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
            spec["sha256"][key] = digest(path)
        for model in ("gin", "graphsage"):
            spec[model] = spec[model][:2]
        self.spec = spec
        graph = Data(x=torch.ones(2, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     y=torch.tensor([1]))
        self.enterContext(patch("campaign.protocol", return_value=spec))
        self.enterContext(patch("campaign_store.protocol", return_value=spec))
        self.enterContext(patch("campaign.load_dataset", return_value=[graph] * 600))
        split = (range(486), range(486, 540), range(540, 600))
        self.enterContext(patch("campaign.load_splits", return_value=[split]))

    def launch(self, *args):
        with patch.object(sys, "argv", ["campaign.py", *args]):
            campaign.main()

    def test_end_to_end_and_resume(self):
        self.launch("--dry-run")
        self.assertFalse(self.root.exists())
        self.launch("--model", "gin", "--variant", "fa", "--max-runs", "1")
        with self.assertRaisesRegex(ValueError, "incompleta"), patch.object(sys, "argv", ["summarize.py"]):
            summarize.main()
        with self.assertRaises(SystemExit):
            self.launch()
        with self.assertRaisesRegex(SystemExit, "incompatibile"):
            self.launch("--resume", "--threads", "2")
        self.launch("--selection-only", "--resume")
        self.assertEqual(len(list(self.root.rglob("summary.json"))), 8)
        for path in self.root.rglob("summary.json"):
            self.assertNotIn("test_acc", json.loads(path.read_text()))
        self.launch("--resume")
        self.launch("--status")
        with patch("campaign.execute", side_effect=AssertionError):
            self.launch("--resume")
        self.assertEqual(len(list(self.root.rglob("summary.json"))), 20)
        with patch.object(sys, "argv", ["summarize.py"]):
            summarize.main()
        result = json.loads((self.root / "table2.json").read_text())
        self.assertEqual(len(result["series"]), 4)
        self.assertTrue((self.root / "table2-folds.csv").exists())

    def test_resume_preserves_interrupted_attempt_and_rejects_duplicate(self):
        args = ["--model", "graphsage", "--variant", "base", "--max-runs", "1"]
        with patch("campaign.run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.launch(*args)
        for index in (self.root / "experiments.csv", Path("results/experiments.csv")):
            with index.open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["status"], "INTERRUPTED")
        self.launch("--resume", *args)
        original = next(self.root.rglob("best.pt")).parent
        self.assertEqual(len(list(self.root.rglob("summary.json"))), 2)
        shutil.copytree(original, original.with_name("duplicate"))
        with self.assertRaisesRegex(ValueError, "duplicato"):
            completed_runs(self.root, read_manifest(self.root))

    def test_only_coordinator_indexes_short_campaign_and_status_ignores_csv(self):
        args = ["--model", "gin", "--variant", "base", "--selection-only", "--workers", "2"]
        refresh = experiment_log.update_registries

        def first_refresh(root):
            # Se un processo figlio ha ricostruito il CSV esiste già il lock.
            self.assertFalse((root / ".experiments.lock").exists())
            self.assertFalse(Path("results/.experiments.lock").exists())
            self.assertEqual(len(list(root.rglob("summary.json"))), 2)
            refresh(root)

        with patch("experiment_log.update_registries", side_effect=first_refresh) as indexed:
            self.launch(*args)
            indexed.assert_called_once_with(self.root)
        local = self.root / "experiments.csv"
        local.write_text("obsoleto")
        with patch("experiment_log.update_registries", side_effect=AssertionError):
            self.launch(*args, "--status")
        self.assertIn("completati 2 | mancanti 0", self.output.getvalue().splitlines()[-1])
        self.assertEqual(local.read_text(), "obsoleto")
        with patch("campaign.execute", side_effect=AssertionError):
            self.launch(*args, "--resume")
        with local.open() as stream:
            self.assertEqual([r["status"] for r in csv.DictReader(stream)], ["COMPLETED"] * 2)

    def test_parallel_resume_matches_sequential(self):
        serial = Path("results/serial")
        self.launch("--output-dir", str(serial))
        self.launch("--workers", "2", "--max-runs", "3")
        self.assertEqual(len(list(self.root.rglob("summary.json"))), 3)
        self.launch("--resume", "--workers", "1", "--max-runs", "1")
        self.launch("--resume", "--workers", "2")
        self.launch("--resume", "--workers", "3")
        expected = read_manifest(serial)
        self.assertEqual(read_manifest(self.root), expected)

        def verify(root):
            done = completed_runs(root, expected)
            table = summarize.summarize(expected["protocol"], done)
            with (root / "experiments.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({r["run_dir"] for r in rows}), 20)
            states = {}
            for row in rows:
                self.assertEqual(row["status"], "COMPLETED")
                folder = root / row["run_dir"]
                log = (folder / "experiment.log").read_text()
                self.assertEqual(log.count("RUNNING"), 1)
                self.assertEqual(log.count("COMPLETED"), 1)
                self.assertEqual(log.count("Primo batch test"), int(row["stage"] == "assessment"))
                key = row["model"], row["variant"], row["seed"], row["candidate"]
                states[key] = torch.load(folder / "best.pt", weights_only=True)
                self.assertEqual(states[key].pop("operators"), row["operators"])
                self.assertEqual(row["operators"], expected["operators"])
            return table, states

        table, states = verify(self.root)
        original, checkpoints = verify(serial)
        self.assertEqual(table, original)
        torch.testing.assert_close(states, checkpoints, rtol=0, atol=0)
        with Path("results/experiments.csv").open(newline="") as file:
            self.assertEqual(len(list(csv.DictReader(file))), 40)

    def test_historical_parallel_resume_and_summary(self):
        root = Path("results/benchmark-pyg142")
        args = ["--operators", "pyg142"]
        self.launch(*args, "--dry-run")
        self.assertFalse(root.exists())
        with patch("campaign.run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.launch(*args, "--max-runs", "1")
        self.launch(*args, "--resume", "--workers", "2", "--max-runs", "3")
        self.assertFalse(self.root.exists())
        manifest = read_manifest(root)
        self.assertEqual(manifest["operators"], "pyg142")
        self.assertIn("models/pyg142.py", manifest["sources"])
        path = ["--output-dir", str(root)]
        with self.assertRaisesRegex(SystemExit, "incompatibile"):
            self.launch(*path, "--resume", "--operators", "modern")
        self.launch(*path, "--resume")
        self.launch(*path, "--status")
        with patch("campaign.execute", side_effect=AssertionError):
            self.launch(*args, "--resume")
        with (root / "experiments.csv").open() as index:
            rows = list(csv.DictReader(index))
        self.assertEqual(len(rows), 21)
        self.assertEqual(sum(r["status"] == "INTERRUPTED" for r in rows), 1)
        for row in rows:
            folder = root / row["run_dir"]
            self.assertEqual(row["operators"], "pyg142")
            self.assertEqual(json.loads((folder / "config.json").read_text())["operators"], "pyg142")
            self.assertIn("operatori pyg142", (folder / "experiment.log").read_text())
            if row["status"] == "COMPLETED":
                state = torch.load(folder / "best.pt", weights_only=True)
                self.assertEqual(state["operators"], "pyg142")
                self.assertEqual(bool(row["test_acc"]), row["stage"] == "assessment")
                if row["model"] == "graphsage":
                    self.assertIn("convs.0.weight", state["model"])
        with patch.object(sys, "argv", ["summarize.py", *path]):
            summarize.main()
        table = json.loads((root / "table2.json").read_text())
        self.assertEqual(table["operators"], "pyg142")
        self.assertEqual(len(table["series"]), 4)
        self.assertTrue(all(f["operators"] == "pyg142" for f in table["folds"]))

    def test_worker_failure_is_recorded_and_propagated(self):
        self.spec["gin"][0]["params"]["pooling"] = "invalid"
        with self.assertRaisesRegex(ValueError, "pooling"):
            self.launch("--workers", "2")
        rows = [json.loads(p.read_text()) for p in self.root.rglob("summary.json")]
        self.assertIn("FAILED", [r["status"] for r in rows])
        self.assertNotIn("RUNNING", [r["status"] for r in rows])
        for index in (self.root / "experiments.csv", Path("results/experiments.csv")):
            with index.open() as stream:
                self.assertCountEqual([r["status"] for r in csv.DictReader(stream)],
                                      [r["status"] for r in rows])
        self.assertFalse((self.root / "winners").exists())
        self.assertTrue(all(r["stage"] == "selection" for r in rows))

    def test_resume_rejects_changed_code(self):
        self.launch("--max-runs", "1")
        current = read_manifest(self.root)
        current["sources"]["train.py"] = "changed"
        with self.assertRaisesRegex(SystemExit, "incompatibile"):
            resume_manifest(self.root, current)

    def test_parallel_cuda_is_rejected(self):
        with patch("campaign.resolve_device", return_value=torch.device("cuda")), \
                self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.launch("--device", "auto", "--workers", "2")
        self.assertFalse(self.root.exists())

    def test_tampered_checkpoint_is_rejected(self):
        self.launch("--max-runs", "1")
        next(self.root.rglob("best.pt")).write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "modificati"):
            self.launch("--resume", "--max-runs", "1")
