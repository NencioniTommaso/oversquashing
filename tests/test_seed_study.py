"""Controlli sintetici del disegno incrociato, senza dati o archivi di campagna."""

import csv
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from dataset import make_loaders
from seed_study import CPU, SEEDS, FixedSampler, effects, fit, new_model, reference
from training import evaluate, train_epoch


class SeedStudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = dict(batch_size=4, params=dict(num_layers=3, hidden_dim=8,
                           aggregation="add", learning_rate=0.001))
        self.graphs = [Data(x=torch.randn(n, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                            y=torch.tensor([n % 6])) for n in range(2, 20)]
        self.split = (range(11), range(11, 16), range(16, 18))
        self.train, self.val = ([self.graphs[k] for k in ids] for ids in self.split[:2])
        self.study = dict(config=self.config, device="cpu", study_id="test", epochs=12, patience=500)

    def run_cell(self, folder, i, j, stop=lambda: False):
        state, _ = reference(i, self.config, self.split, 12)
        _, orders = reference(j, self.config, self.split, 12)
        _, common = reference(11, self.config, self.split, 12)
        job = dict(train=torch.stack([r[0] for r in orders]), val=torch.stack([r[1] for r in common]))
        model, opt = new_model(self.config)
        model.load_state_dict(state)
        fit(folder, self.study, dict(init=i, order=j), model, opt, job, self.train, self.val, stop)
        return model, opt

    def test_reference_matches_unmodified_selection(self):
        self.study["epochs"] = 3
        torch.manual_seed(11)
        original, optimizer = new_model(self.config)
        train, val, _ = make_loaders(self.graphs, self.split, 4, benchmark=True)
        expected = []
        for _ in range(3):
            expected.append((*train_epoch(original, train, optimizer, CPU), *evaluate(original, val, CPU)))
        with tempfile.TemporaryDirectory() as tmp:
            model, opt = self.run_cell(Path(tmp), 11, 11)
            torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(opt.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
            with (Path(tmp) / "epochs.csv").open() as stream:
                for row, values in zip(csv.DictReader(stream), expected, strict=True):
                    keys = ("train_loss", "train_acc", "val_loss", "val_acc")
                    self.assertEqual(tuple(float(row[k]) for k in keys), values)

    def test_off_diagonal_resume_discards_uncommitted_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            full, partial = Path(tmp) / "full", Path(tmp) / "partial"
            full.mkdir()
            partial.mkdir()
            expected, ref_opt = self.run_cell(full, 13, 12)
            stop = iter([False]*11 + [True])
            with self.assertRaises(KeyboardInterrupt):
                self.run_cell(partial, 13, 12, lambda: next(stop))
            state = torch.load(partial / "resume.pt", weights_only=True)
            self.assertEqual(state["epoch"], 10)
            with self.assertRaisesRegex(ValueError, "altra prova"):
                self.run_cell(partial, 11, 12)
            model, opt = self.run_cell(partial, 13, 12)
            for name in ("epochs.csv", "steps.csv"):
                self.assertEqual((full / name).read_bytes(), (partial / name).read_bytes())
            torch.testing.assert_close(model.state_dict(), expected.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), rtol=0, atol=0)

    def test_tie_resets_patience_and_last_best_is_saved(self):
        self.study["patience"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch("seed_study.evaluate", side_effect=[(1, a) for a in (.6, .5, .6, .4, .3)]):
                self.run_cell(folder, 12, 13)
            best = torch.load(folder / "best.pt", weights_only=True)
            last = torch.load(folder / "resume.pt", weights_only=True)
            self.assertEqual((best["epoch"], last["epoch"]), (3, 5))

    def test_schedule_and_additive_effects(self):
        with self.assertRaises(ValueError):
            FixedSampler(torch.tensor([0, 1, 1]))
        rows = [dict(init=i, order=j, value=i+2*j) for i, j in product(SEEDS, repeat=2)]
        result = effects(rows, "value")
        self.assertEqual(result["mean"], 36)
        self.assertEqual(result["by_init"][13], 37)
        self.assertEqual(result["by_order"][13], 38)
        self.assertTrue(all(x == 0 for row in result["interaction_pp"].values() for x in row.values()))
        rows[0]["value"] += 9
        self.assertEqual(effects(rows, "value")["interaction_pp"][11][11], 4)
