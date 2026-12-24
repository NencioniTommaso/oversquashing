"""Verifiche della strumentazione su piccoli grafi sintetici, senza ENZYMES."""

import copy
import csv
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from dataset import make_loaders
from diagnose_gradients import CPU, Trace, probe, replay, skip_test, vector
from models import GraphSAGE
from summarize_gradients import final_probe
from training import evaluate, train_epoch


class GradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = GraphSAGE(2, 4, 2, aggregation="add", use_fa=True, operators="pyg142")
        self.graphs = [Data(x=torch.randn(i, 2), y=torch.tensor([i % 2]),
                            edge_index=torch.tensor([[0, 1], [1, 0]])) for i in range(2, 11)]
        self.batch = Batch.from_data_list(self.graphs[:3])

    def test_passive_step(self):
        other = copy.deepcopy(self.model)
        for model in (other, self.model):
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            if model is self.model:
                trace = Trace(model)
                trace.attach(opt)
            before = vector(model.parameters())
            F.cross_entropy(model(self.batch), self.batch.y).backward()
            expected = vector(p.grad for p in model.parameters()).double().norm()
            opt.step()
            if model is other:
                expected_state = opt.state_dict()
        trace.close()
        torch.testing.assert_close(other.state_dict(), self.model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(expected_state, opt.state_dict(), rtol=0, atol=0)
        row, = trace.rows
        self.assertAlmostEqual(row["grad"], expected.item())
        delta = (vector(other.parameters()) - before).double().norm()
        self.assertAlmostEqual(row["delta"], delta.item())

    def test_silent_graphs_and_probe(self):
        with torch.no_grad():
            self.model.fc1.weight.zero_()
            self.model.fc1.bias.fill_(-1)
            self.model.fc2.bias.zero_()
        original = copy.deepcopy(self.model.state_dict())
        add, mean = probe(self.model, self.batch)
        self.assertEqual(self.model.convs[-1].aggr, "add")
        torch.testing.assert_close(original, self.model.state_dict(), rtol=0, atol=0)
        self.assertNotEqual(add["rms3"], mean["rms3"])
        for row in (add, mean):
            self.assertEqual(row["silent"], 3)
            self.assertEqual(row["grad_body"], 0)
            self.assertEqual(row["grad_weight"], 0)
            self.assertGreater(row["grad_bias"], 0)

    def test_ceiling_on_identical_features(self):
        with torch.no_grad():
            self.model.fc1.weight.zero_()
            self.model.fc1.bias.fill_(-1)
            self.model.fc2.bias.copy_(torch.tensor([0., 1.]))
        # Etichette 0, 1, 0. Il modello predice sempre 1.
        row = final_probe(self.model, self.batch)
        self.assertEqual(row["counts"], [2, 1])
        self.assertAlmostEqual(row["accuracy_pct"], 100 / 3)
        self.assertAlmostEqual(row["ceiling_pct"], 200 / 3)
        self.assertEqual(row["silent_body"], 0)
        self.assertEqual(row["silent_weight"], 0)
        self.assertGreater(row["silent_bias"], 0)

    def test_replay_resume_and_shuffle(self):
        loaders = make_loaders(self.graphs, (range(5), [5, 6], [7, 8]), 2, benchmark=True)
        train, val, test = loaders
        rng = torch.get_rng_state()
        list(test)
        expected = torch.get_rng_state()
        torch.set_rng_state(rng)
        skip_test(2, 2)
        self.assertTrue(torch.equal(expected, torch.get_rng_state()))

        rng = torch.get_rng_state()
        reference = copy.deepcopy(self.model)
        opt = torch.optim.Adam(reference.parameters())
        metrics = []
        for epoch in (1, 2):
            loss, acc = train_epoch(reference, train, opt, CPU)
            evaluate(reference, test, CPU)
            vloss, vacc = evaluate(reference, val, CPU)
            metrics.append(dict(epoch=epoch, train_loss=loss, train_acc=acc,
                                val_loss=vloss, val_acc=vacc))
        best = dict(epoch=2, model=reference.state_dict(), optimizer=opt.state_dict())
        torch.set_rng_state(rng)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for n in (1, 2):
                model = copy.deepcopy(self.model)
                replay(model, torch.optim.Adam(model.parameters()), (train, val, 2),
                       metrics[:n], best, folder, 2)
                if n == 1:
                    torch.rand(7)
                    with (folder / "steps.csv").open("a") as file:
                        file.write("riga incompleta")
            with (folder / "steps.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["epoch"] for r in rows], ["1"] * 3 + ["2"] * 3)
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
