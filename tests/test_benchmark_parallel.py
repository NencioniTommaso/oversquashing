"""Confronto fra worker e ripresa del benchmark su grafi sintetici."""

import csv
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import benchmark_parallel as bench
from protocol import digest, protocol


class BenchmarkTests(unittest.TestCase):
    def test_stratified_sample_keeps_original_ids(self):
        spec = protocol()
        self.assertEqual(bench.sample_candidates(spec, None), spec["gin"][:24])
        sample = bench.sample_candidates(spec, 48)
        self.assertEqual(sample, bench.sample_candidates(protocol(), 48))
        self.assertEqual(len({c["candidate"] for c in sample}), 48)
        counts = Counter()
        for c in sample:
            self.assertEqual(spec["gin"][c["candidate"] - 1], c)
            counts[c["batch_size"], c["params"]["num_layers"], c["params"]["hidden_dim"]] += 1
        self.assertEqual(sorted(counts.values()), [6] * 8)

    def test_schedule_and_invalid_options(self):
        args = bench.parse_args(["--workers", "12", "16", "24", "--repeats", "3"])
        self.assertEqual(args.output_dir, Path("benchmarks/parallel"))
        order = [w for _, w in bench.schedule(args.workers, args.repeats)]
        self.assertEqual(order, [12, 16, 24, 16, 24, 12, 24, 12, 16])
        for options in (["--workers", "0"], ["--repeats", "0"], ["--candidates", "27"],
                        ["--workers", "32", "--candidates", "16"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(options)

    def test_ranking_uses_median_of_totals(self):
        rows = [dict(workers=w, variant_seconds=dict(base=b, fa=f), process_peak_ram_mib=ram)
                for w, b, f, ram in [(12, 2, 8, 1), (12, 8, 2, 1), (12, 2, 2, 1),
                                     (24, 5, 4, 90), (24, 5, 4, 90), (24, 5, 55, 90)]]
        fast, slow = bench.summarize(rows, ["base", "fa"])
        self.assertEqual((fast["workers"], fast["median_seconds"]), (24, 9))
        self.assertEqual(slow["median_seconds"], 10)
        self.assertEqual(slow["variant_medians"], {"base": 2, "fa": 2})

    def test_interrupted_trial_indexes_partial_logs_without_saving_times(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def interrupted(folder, *args):
                run = folder / "fold-0/seed-11/attempt"
                run.mkdir(parents=True)
                (run / "summary.json").write_text('{"status": "INTERRUPTED"}')
                raise KeyboardInterrupt

            with patch.object(bench, "measure", interrupted), self.assertRaises(KeyboardInterrupt):
                bench.run_trials(root, {}, [], ["base"], [(1, 2)])
            index, = root.glob("*/experiments.csv")
            with index.open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["status"], "INTERRUPTED")
            self.assertFalse((root / "timings.json").exists())

    def test_both_variants_parallel_interruption_and_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.enterContext(redirect_stdout(io.StringIO()))
        spec = protocol()
        for key in spec["sha256"]:
            path = Path("data") / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
            spec["sha256"][key] = digest(path)
        graph = Data(x=torch.ones(3, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     y=torch.tensor([1]))
        self.enterContext(patch("campaign_store.protocol", return_value=spec))
        self.enterContext(patch("benchmark_parallel.load_dataset", return_value=[graph] * 6))
        self.enterContext(patch("benchmark_parallel.load_splits", return_value=[([0, 1, 2], [3, 4], [5])]))
        # Anche scegliendo results/ per errore, nessun worker deve acquisire
        # il lock globale né leggere le campagne precedenti.
        output = Path("results/benchmarks")
        args = ["--workers", "1", "2", "--operators", "pyg142", "--variant", "both",
                "--candidates", "8", "--epochs", "1", "--output-dir", str(output)]
        self.enterContext(patch("experiment_log.update_registries", side_effect=AssertionError))
        indexed = self.enterContext(patch.object(bench, "rebuild_registry", wraps=bench.rebuild_registry))
        measure = bench.measure

        def stop_before_second(*params):
            if params[-1] == 2:
                raise KeyboardInterrupt
            return measure(*params)

        with patch.object(bench, "measure", stop_before_second), self.assertRaises(KeyboardInterrupt):
            bench.main(args)
        root, = output.iterdir()
        self.assertEqual(indexed.call_count, 1)
        self.assertEqual(len(json.loads((root / "timings.json").read_text())), 1)
        self.assertFalse((root / "ranking.json").exists())
        resume = [*args, "--resume", str(root)]
        with patch.object(bench, "measure", wraps=measure) as measured:
            bench.main(resume)
            self.assertEqual(measured.call_count, 1)
        trials = json.loads((root / "timings.json").read_text())
        self.assertEqual(len(trials), 2)
        self.assertEqual(set(trials[1]["variant_seconds"]), {"base", "fa"})
        self.assertEqual(len(list((root / trials[1]["folder"] / "ready").iterdir())), 2)
        self.assertEqual(len(list(root.rglob("best.pt"))), 32)
        self.assertEqual(len(list(root.rglob("experiment.log"))), 32)
        self.assertFalse(Path("results/experiments.csv").exists())
        self.assertFalse(Path("results/.experiments.lock").exists())
        self.assertEqual([call.args[0] for call in indexed.call_args_list],
                         [root / trial["folder"] for trial in trials])
        for trial in trials:
            with (root / trial["folder"] / "experiments.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertTrue(all(row["status"] == "COMPLETED" for row in rows))
        for path in root.rglob("summary.json"):
            row = json.loads(path.read_text())
            self.assertEqual((row["stage"], row["operators"]), ("selection", "pyg142"))
            self.assertNotIn("test_acc", row)
        with patch.object(bench, "measure", side_effect=AssertionError):
            bench.main(resume)
        self.assertEqual(indexed.call_count, 2)
        with self.assertRaisesRegex(ValueError, "Piano diverso"):
            bench.main([*resume, "--epochs", "2"])
        next(root.rglob("metrics.csv")).write_text("corrotto")
        with self.assertRaisesRegex(ValueError, "modificati"):
            bench.main(resume)
