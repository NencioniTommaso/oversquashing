"""Verifiche dei due classificatori su grafi piccoli, senza scaricare dati."""

import unittest

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from models import GIN, GraphSAGE
from models.fa import fully_adjacent_edges


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        # Due grafi con un solo collegamento bidirezionale e alcuni nodi isolati.
        edges = torch.tensor([[0, 1], [1, 0]])
        self.graphs = [
            Data(x=torch.randn(n, 3), edge_index=edges, y=torch.tensor([label]))
            for label, n in enumerate((3, 5))
        ]
        self.data = Batch.from_data_list(self.graphs)

    def test_fully_adjacent_edges(self):
        edges = fully_adjacent_edges(self.data.batch)
        expected = {(i, j) for nodes in (range(3), range(3, 8))
                    for i in nodes for j in nodes}
        self.assertEqual(edges.shape, (2, 34))
        self.assertEqual(set(map(tuple, edges.t().tolist())), expected)

    def test_only_last_layer_changes(self):
        original = self.data.edge_index.clone()
        for model_type in (GIN, GraphSAGE):
            base = model_type(3, 8, 2)
            fa = model_type(3, 8, 2, use_fa=True)
            fa.load_state_dict(base.state_dict())
            self.assertEqual(sum(p.numel() for p in base.parameters()),
                             sum(p.numel() for p in fa.parameters()))

            for model in (base, fa):
                # Osserviamo gli archi realmente ricevuti da ogni convoluzione.
                seen = []
                for conv in model.convs:
                    conv.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
                model(self.data)
                expected = [original] * len(model.convs)
                if model.use_fa:
                    expected[-1] = fully_adjacent_edges(self.data.batch)
                torch.testing.assert_close(seen, expected)
                torch.testing.assert_close(self.data.edge_index, original)

    def test_training_and_evaluation(self):
        for use_fa in (False, True):
            models = [
                GIN(3, 8, 2, dropout=0.5, train_eps=True, use_fa=use_fa),
                GIN(3, 8, 2, pooling="mean", use_fa=use_fa),
                GraphSAGE(3, 8, 2, use_fa=use_fa),
                GraphSAGE(3, 8, 2, aggregation="add", use_fa=use_fa),
                GraphSAGE(3, 8, 2, aggregation="max", use_fa=use_fa),
            ]
            for model in models:
                logits = model(self.data)
                self.assertEqual(logits.shape, (2, 2))
                F.cross_entropy(logits, self.data.y).backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

                model.eval()
                with torch.no_grad():
                    together = model(self.data)
                    separate = [model(Batch.from_data_list([g])) for g in self.graphs]
                    torch.testing.assert_close(together, model(self.data))
                    torch.testing.assert_close(together, torch.cat(separate))

    def test_gin_formula(self):
        model = GIN(3, 8, 2, num_layers=1, use_fa=True).eval()
        data = Batch.from_data_list([self.graphs[0]])
        h = model.encoder(data.x)
        # Con diagonale FA e epsilon=0 il nodo appare nella somma e nel termine proprio.
        updated = model.convs[0].nn(h + h.sum(dim=0))
        expected = model.heads[0](h).sum(dim=0) + model.heads[1](updated.sum(dim=0))
        torch.testing.assert_close(model(data)[0], expected)

    def test_graphsage_formula(self):
        model = GraphSAGE(3, 8, 2, num_layers=2, use_fa=True)
        data = Batch.from_data_list([self.graphs[0]])
        first, last = model.convs
        x = data.x
        # I primi due nodi sono vicini tra loro, il terzo è isolato.
        neighbors = torch.stack([x[1], x[0], torch.zeros_like(x[2])])
        h1 = first.lin_l(neighbors) + first.lin_r(x)
        h2 = last.lin_l(h1.mean(dim=0)) + last.lin_r(h1)
        pooled = torch.cat([h1, h2], dim=1).amax(dim=0)
        expected = model.fc2(torch.relu(model.fc1(pooled)))
        torch.testing.assert_close(model(data)[0], expected)
