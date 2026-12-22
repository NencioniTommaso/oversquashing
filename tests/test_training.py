"""Test CPU del training su tre grafi, senza usare il dataset di test."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models import GIN
from train import resolve_device
from training import evaluate, fit, load_checkpoint, train_epoch


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.device = torch.device("cpu")
        edges = torch.tensor([[0, 1], [1, 0]])
        graphs = [Data(x=torch.randn(2, 3), edge_index=edges, y=torch.tensor([y]))
                  for y in (0, 1, 1)]
        self.loader = DataLoader(graphs, batch_size=2)
        self.model = GIN(3, 4, 2, num_layers=1)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)

    def test_device_without_cuda(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), self.device)
            with self.assertRaisesRegex(ValueError, "CUDA"):
                resolve_device("cuda")

    def test_training_updates_weights_and_validation_does_not(self):
        weight = self.model.heads[0].weight
        initial = weight.detach().clone()
        train_epoch(self.model, self.loader, self.optimizer, self.device)
        self.assertFalse(torch.equal(weight, initial))

        # Includiamo anche le statistiche di BatchNorm tra i valori da controllare.
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        loss, acc = evaluate(self.model, self.loader, self.device)
        self.assertFalse(self.model.training)
        torch.testing.assert_close(self.model.state_dict(), before)

        # Batch di 2 e 1 grafi. Le medie devono coincidere con il batch unico.
        combined = DataLoader(self.loader.dataset, batch_size=3)
        full_loss, full_acc = evaluate(self.model, combined, self.device)
        self.assertAlmostEqual(loss, full_loss, places=5)
        self.assertEqual(acc, full_acc)

    def test_early_stopping_and_checkpoint(self):
        # Solo la validation loss è controllata. I passi di Adam sono reali.
        losses = iter([1.0, 1.0, 1.1, 1.2])
        predictions = []

        @torch.no_grad()
        def validation(model, loader, device):
            model.eval()
            predictions.append(model(next(iter(loader))))
            return next(losses), 0.5

        scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2, gamma=0.5)
        with tempfile.TemporaryDirectory() as folder:
            with patch("training.evaluate", validation), self.assertLogs("oversquashing") as logs:
                result = fit(self.model, self.loader, self.loader, self.optimizer,
                             self.device, Path(folder), epochs=8, patience=2, scheduler=scheduler)

            messages = "\n".join(logs.output)
            self.assertIn("Early stopping", messages)
            self.assertIn("Scheduler", messages)
            self.assertEqual(messages.count("Salvato best.pt"), 2)
            self.assertTrue(result["early_stopped"])
            self.assertEqual(result["epochs_run"], 4)
            self.assertEqual(result["best_epoch"], 2)
            batch = next(iter(self.loader))
            torch.testing.assert_close(self.model(batch), predictions[1])

            new_model = GIN(3, 4, 2, num_layers=1)
            saved = load_checkpoint(new_model, Path(folder) / "best.pt", self.device)
            self.assertEqual(saved["scheduler"]["last_epoch"], 2)
            self.assertEqual(saved["optimizer"]["param_groups"][0]["lr"], 0.005)
            torch.testing.assert_close(new_model(batch), predictions[1])
