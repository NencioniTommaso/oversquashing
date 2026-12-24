"""Prove sintetiche del confronto controllato. Nessuna dipendenza dai log di logos."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from ablation import (ARMS, CLIP, SLOPE, StudyModel, StudyTrace, completed, fit_study,
                      make_study_loaders, read_study)
from campaign_store import fingerprint
from diagnose_gradients import norm, vector
from train import build_model


class AblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.params = dict(num_layers=3, hidden_dim=8, aggregation="add", learning_rate=.001)
        self.graphs = [Data(x=torch.randn(n, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                            y=torch.tensor([n % 6])) for n in range(2, 13)]
        self.batch = Batch.from_data_list(self.graphs[:3])
        self.split = (range(7), [7, 8], [9, 10])

    def test_reference_and_mean_only_at_the_last_layer(self):
        for arm in ARMS:
            torch.manual_seed(21)
            ref, _, _ = build_model("graphsage", "fa", self.params, torch.device("cpu"),
                                      operators="pyg142")
            torch.manual_seed(21)
            model = StudyModel(arm, self.params)
            torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
            if arm == "mean":
                ref.convs[-1].aggr = "mean"
            if arm == "leaky":
                # L'input di fc2 deve coincidere con la LeakyReLU calcolata a mano.
                z = []
                ref.fc1.register_forward_hook(lambda m, args, out: z.append(out))
                ref(self.batch)
                expected = ref.fc2(torch.where(z[0] > 0, z[0], SLOPE * z[0]))
            else:
                expected = ref(self.batch)
            actual = model(self.batch)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            F.cross_entropy(actual, self.batch.y).backward()
            F.cross_entropy(expected, self.batch.y).backward()
            torch.testing.assert_close(vector(p.grad for p in model.parameters()),
                                       vector(p.grad for p in ref.parameters()), rtol=0, atol=0)

    def test_negative_features_and_clipping(self):
        for arm in ARMS:
            model = StudyModel(arm, self.params)
            with torch.no_grad():
                model.fc1.weight.zero_()
                model.fc1.bias.fill_(-1.)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            trace = StudyTrace(model)
            trace.attach(opt)
            (100 * F.cross_entropy(model(self.batch), self.batch.y)).backward()
            before = vector(p.grad for p in model.parameters())
            opt.step()
            trace.close()
            row, = trace.rows
            self.assertEqual(row["nonpositive"], 3)
            self.assertEqual(row["silent"], 0 if arm == "leaky" else 3)
            self.assertEqual(row["grad_body"] > 0, arm == "leaky")
            self.assertGreater(row["grad"], CLIP)
            self.assertAlmostEqual(row["grad"], norm(before))
            applied = vector(p.grad for p in model.parameters())
            if arm == "clip":
                self.assertAlmostEqual(row["grad_applied"], CLIP, places=5)
                torch.testing.assert_close(applied, before * (CLIP / norm(before)))
            else:
                self.assertTrue(torch.equal(before, applied))

    def test_restart_reproduces_weights_order_and_metrics(self):
        study = dict(study_id="abc", epochs=12, patience=500, device="cpu")
        def run(folder, stop):
            torch.manual_seed(23)
            model = StudyModel("clip", self.params)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            fit_study(folder, study, dict(arm="clip", seed=23), model, opt,
                      make_study_loaders(self.graphs, self.split, 4), 2, stop)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full, partial = root / "full", root / "partial"
            full.mkdir()
            partial.mkdir()
            run(full, lambda: False)
            stops = iter([False]*11 + [True])
            with self.assertRaises(KeyboardInterrupt):
                run(partial, lambda: next(stops))
            torch.rand(7)
            run(partial, lambda: False)
            for name in ("epochs.csv", "steps.csv"):
                self.assertEqual((full / name).read_bytes(), (partial / name).read_bytes())
            for name in ("resume.pt", "best.pt"):
                expected = torch.load(full / name, weights_only=True)
                actual = torch.load(partial / name, weights_only=True)
                if name == "resume.pt":
                    self.assertEqual(actual["key"], expected["key"])
                    for key in ("model", "optimizer", "rng", "epoch", "offsets"):
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                    actual, expected = actual["best"], expected["best"]
                for key in ("model", "optimizer"):
                    torch.testing.assert_close(actual.pop(key), expected.pop(key), rtol=0, atol=0)
                self.assertEqual(actual, expected)
            with (partial / "epochs.csv").open() as file:
                rows = list(csv.DictReader(file))
            last_best = max(rows, key=lambda x: (float(x["val_acc"]), int(x["epoch"])))
            self.assertEqual(actual["epoch"], int(last_best["epoch"]))

    def test_changed_manifest_or_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = dict(epochs=3)
            study = dict(manifest, study_id=fingerprint(manifest))
            path = root / "study.json"
            path.write_text(json.dumps(study))
            self.assertEqual(read_study(root), study)
            path.write_text(json.dumps(dict(study, epochs=4)))
            with self.assertRaises(ValueError):
                read_study(root)
            record = dict(study_id=study["study_id"], arm="clip", seed=23, status="COMPLETED",
                          files={"best.pt": "incorrect"})
            (root / "run.json").write_text(json.dumps(record))
            (root / "best.pt").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                completed(root, study, "clip", 23)


class ComparisonTests(unittest.TestCase):
    def test_orders_agree_beyond_original_early_stop(self):
        from summarize_ablation import verify_pairing

        orders = {}
        record = {"initialization": "same"}
        rows = [dict(train_order=i, val_order=i+10) for i in range(3)]
        verify_pairing(orders, 21, record, rows[:1])
        verify_pairing(orders, 21, record, rows)
        with self.assertRaises(ValueError):
            verify_pairing(orders, 21, record, rows[:2] + [dict(rows[2], val_order=-1)])
        with self.assertRaises(ValueError):
            verify_pairing(orders, 21, {"initialization": "changed"}, rows)

    def test_common_window_uses_only_shared_epochs(self):
        from summarize_ablation import matched_window

        early = [dict(train_acc=0., silent_pct=100)] + [dict(train_acc=.75, silent_pct=20)] * 50
        longer = early + [dict(train_acc=1., silent_pct=0)] * 100
        curves = {("original", 21): early, ("mean", 21): longer}
        metrics = [dict(arm="original", seed=21, val_pct=20), dict(arm="mean", seed=21, val_pct=45)]
        matched_window(curves, metrics)
        self.assertEqual(metrics[1]["paired_val_pp"], 25)
        for row in metrics:
            self.assertEqual(row["common_end"], 51)
            self.assertEqual(row["common_train_pct"], 75)
            self.assertEqual(row["common_silent_pct"], 20)


class FoldTests(unittest.TestCase):
    def test_default_paths_keep_the_old_results_separate(self):
        from ablation import output_dir

        self.assertEqual(output_dir(3), Path("results/ablation"))
        self.assertEqual(len({output_dir(i) for i in range(10)}), 10)

    def test_fold_changes_the_manifest_and_prevents_wrong_resume(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from ablation import CANDIDATE, launch, make_study
        from protocol import protocol

        fake = dict(protocol=protocol())
        with patch("ablation.new_manifest", return_value=fake), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = [make_study(torch.device("cpu"), 3, fold) for fold in (7, 9)]
            self.assertNotEqual(first["study_id"], second["study_id"])
            self.assertEqual(first["config"], second["config"])
            self.assertEqual(second["config"]["candidate"], CANDIDATE)
            (root / "study.json").write_text(json.dumps(first))
            args = SimpleNamespace(device="cpu", workers=1, output_dir=root, epochs=3,
                                   fold=9, resume=True)
            with self.assertRaisesRegex(ValueError, "fold"):
                launch(args)
            self.assertEqual(read_study(root), first)

    def test_refuse_reference_with_another_winner(self):
        from unittest.mock import patch
        from summarize_ablation import verify_control

        manifest = dict.fromkeys(("operators", "protocol", "data", "sources", "threads", "device"))
        study = dict(fold=9, campaign=manifest, config=dict(candidate=55))
        with tempfile.TemporaryDirectory() as tmp, patch("summarize_ablation.read_manifest",
                                                         return_value=manifest):
            path = Path(tmp) / "ENZYMES/graphsage/fa/fold-9/seed-21/run"
            path.mkdir(parents=True)
            (path / "summary.json").write_text(json.dumps(dict(candidate=57)))
            with self.assertRaisesRegex(ValueError, "57"):
                verify_control(Path(tmp), 21, [], {}, study)
