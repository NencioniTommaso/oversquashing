"""Confronto indipendente con i file TU, senza usare il parser di PyG."""

import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from dataset import load_enzymes, load_splits, make_loaders
from models import GIN, GraphSAGE


class LoaderTests(unittest.TestCase):
    def test_shuffle_preserves_split_membership(self):
        graphs = list(range(9))
        split = ([4, 8, 0, 3], [6, 1, 5], [7, 2])
        for options, eval_sampler in [({}, RandomSampler), ({"shuffle_eval": False}, SequentialSampler)]:
            loaders = make_loaders(graphs, split, batch_size=2, **options)
            for loader, ids, expected in zip(loaders, split, (RandomSampler, eval_sampler, eval_sampler)):
                with self.subTest(options=options, ids=ids):
                    self.assertIsInstance(loader.sampler, expected)
                    visited = [i for batch in loader for i in batch.tolist()]
                    self.assertCountEqual(visited, ids)
                    if expected is SequentialSampler:
                        self.assertEqual(visited, ids)


@unittest.skipUnless(Path("data/ENZYMES.zip").exists(), "Scaricare ENZYMES come nel README")
class EnzymesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = load_enzymes()

    def test_graphs_in_file_order(self):
        with ZipFile("data/ENZYMES.zip") as archive:
            def read(field, dtype=int):
                with archive.open(f"ENZYMES/ENZYMES_{field}.txt") as file:
                    return np.loadtxt(file, delimiter=",", dtype=dtype)

            ids = read("graph_indicator")
            labels = read("node_labels")
            attrs = read("node_attributes", np.float32)
            targets = read("graph_labels")
            edges = read("A") - 1

        # Il file usa ID da 1. I nodi di ogni grafo sono consecutivi.
        self.assertTrue(np.all(ids[:-1] <= ids[1:]))
        self.assertEqual(len(self.graphs), len(targets))
        self.assertEqual(len(targets), 600)
        self.assertEqual(attrs.shape, (19580, 18))
        self.assertEqual(len(edges), 74564)
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        np.testing.assert_array_equal(np.bincount(targets)[1:], [100] * 6)
        self.assertEqual(set(labels), {1, 2, 3})
        self.assertEqual(set(targets), set(range(1, 7)))
        np.testing.assert_array_equal(ids[edges[:, 0]], ids[edges[:, 1]])
        one_hot = np.eye(3, dtype=np.float32)[labels - 1]
        features = np.column_stack((one_hot, attrs))

        isolated = 0
        for i, graph in enumerate(self.graphs):
            with self.subTest(graph_id=i + 1):
                nodes = np.flatnonzero(ids == i + 1)
                local_edges = edges[ids[edges[:, 0]] == i + 1] - nodes[0]
                self.assertGreater(len(nodes), 1)
                self.assertGreater(len(local_edges), 0)
                self.assertEqual(graph.y.item(), targets[i] - 1)
                np.testing.assert_array_equal(graph.x.numpy(), features[nodes])
                expected = sorted(map(tuple, local_edges.tolist()))
                actual = sorted(map(tuple, graph.edge_index.t().tolist()))
                self.assertEqual(actual, expected)
                self.assertTrue(graph.is_undirected())
                self.assertFalse(graph.has_self_loops())
                isolated += len(nodes) - len(np.unique(local_edges))
        self.assertEqual(isolated, 106)

    def test_splits_and_batch(self):
        splits = load_splits(len(self.graphs))
        for split in splits:
            self.assertEqual(list(map(len, split)), [486, 54, 60])
        train, validation, test = make_loaders(self.graphs, splits[0])
        self.assertEqual([len(train), len(validation), len(test)], [16, 2, 2])
        batch = next(iter(train))
        self.assertEqual(batch.x.shape, (len(batch.batch), 21))
        self.assertEqual(batch.y.shape, (32,))
        source, target = batch.edge_index
        self.assertTrue(torch.equal(batch.batch[source], batch.batch[target]))

    def test_pilot_models_on_training_batch(self):
        torch.manual_seed(11)
        split = load_splits(len(self.graphs))[0]
        train, _, _ = make_loaders(self.graphs, split)
        batch = next(iter(train))
        for model_type, expected_params in ((GIN, 11838), (GraphSAGE, 8838)):
            for use_fa in (False, True):
                with self.subTest(model=model_type.__name__, use_fa=use_fa):
                    torch.manual_seed(11)
                    model = model_type(21, 32, 6, use_fa=use_fa)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), expected_params)
                    logits = model(batch)
                    self.assertEqual(logits.shape, (32, 6))
                    loss = torch.nn.functional.cross_entropy(logits, batch.y)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for p in model.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
