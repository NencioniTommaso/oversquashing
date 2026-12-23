"""Formule e gradienti della modalità storica su grafi omogenei, anche isolati."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch_geometric.data import Batch, Data

from models import GIN, GraphSAGE
from models.fa import fully_adjacent_edges
from models.pyg142 import GINConv142, SAGEConv142, first_max
from training import load_checkpoint


class HistoricalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.tensor([[2.], [3.], [5.]])
        self.full = fully_adjacent_edges(torch.zeros(3, dtype=torch.long))

    def test_gin_loops_epsilon_and_isolates(self):
        # Due copie della diagonale devono sparire. Il nodo 2 resta isolato.
        edges = torch.tensor([[0, 0, 0, 1, 2], [0, 0, 1, 0, 2]])
        layer = GINConv142(nn.Identity(), eps=.5, train_eps=True)
        x = self.x.clone().requires_grad_()
        out = layer(x, edges)
        torch.testing.assert_close(out, torch.tensor([[6.], [6.5], [7.5]]))
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[2.5], [2.5], [1.5]]))
        torch.testing.assert_close(layer.eps.grad, torch.tensor([10.]))
        frozen = GINConv142(nn.Identity())
        self.assertFalse(frozen.eps.requires_grad)
        torch.testing.assert_close(frozen(x, self.full), torch.full_like(x, 10.))
        torch.testing.assert_close(frozen(x, edges[:, :2]), x)

    def test_sage_projection_before_reduction_and_bias_after(self):
        for aggr, expected in (("mean", -10/3), ("max", -2.), ("add", -10.)):
            # Il peso negativo distingue max(Wx) da W max(x).
            layer = SAGEConv142(1, 1, aggr)
            with torch.no_grad():
                layer.weight.fill_(-1)
                layer.bias.fill_(1)
            torch.testing.assert_close(layer(self.x, self.full),
                                       torch.full_like(self.x, expected + 1))
            edges = torch.tensor([[0, 0, 0, 2], [0, 0, 1, 2]])
            out = layer(self.x, edges)
            torch.testing.assert_close(out[[0, 2]], torch.tensor([[-1.], [-4.]]))
            self.assertEqual(out[1].item(), {"mean": -1.5, "add": -4., "max": -1.}[aggr])

    def test_max_first_per_feature_and_threshold(self):
        x = torch.tensor([[2., -4.], [2., -1.], [2., -1.], [-10001., -10000.]],
                         requires_grad=True)
        out = first_max(x, torch.tensor([1, 1, 1, 0]), 3)
        torch.testing.assert_close(out, torch.tensor([[0., -10000.], [2., -1.], [0., 0.]]))
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 1.]]))

    def test_edge_order_and_global_max_backward(self):
        # Ordine degli archi entranti in 0 dopo aver messo il loop in coda:
        # nodo 2, nodo 1, nodo 0. Tutti hanno lo stesso valore.
        edges = torch.tensor([[0, 2, 1], [0, 0, 0]])
        layer = SAGEConv142(1, 1, "max")
        with torch.no_grad():
            layer.weight.fill_(1)
        x = torch.ones(3, 1, requires_grad=True)
        out = layer(x, edges)
        model = GraphSAGE(1, 1, 2, operators="pyg142")
        model.pool(out, torch.zeros(3, dtype=torch.long)).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[0.], [0.], [1.]]))

    def test_batched_predictions_and_fa_only_on_last_layer(self):
        graphs = [Data(x=torch.randn(n, 2), edge_index=torch.tensor([[0, 1], [1, 0]]))
                  for n in (2, 4)]
        graphs.append(Data(x=torch.ones(1, 2), edge_index=torch.empty(2, 0, dtype=torch.long)))
        data = Batch.from_data_list(graphs)
        for cls in (GIN, GraphSAGE):
            for fa in (True, False):
                net = cls(2, 4, 3, num_layers=2, use_fa=fa, operators="pyg142").eval()
                seen = []
                for conv in net.convs:
                    conv.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
                logits = net(data)
                expected = fully_adjacent_edges(data.batch) if fa else data.edge_index
                torch.testing.assert_close(seen, [data.edge_index, expected])
                separate = torch.cat([net(Batch.from_data_list([g])) for g in graphs])
                torch.testing.assert_close(logits, separate)
                logits.sum().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_incompatible_gin_checkpoint_even_when_keys_match(self):
        modern = GIN(2, 4, 3)
        historical = GIN(2, 4, 3, operators="pyg142")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save({"model": modern.state_dict()}, path)
            load_checkpoint(modern, path, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "Operatori"):
                load_checkpoint(historical, path, torch.device("cpu"))
            torch.save({"model": historical.state_dict(), "operators": "pyg142"}, path)
            with self.assertRaisesRegex(ValueError, "Operatori"):
                load_checkpoint(modern, path, torch.device("cpu"))
