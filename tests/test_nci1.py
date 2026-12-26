"""NCI1. Confronto con i file TU e campagna completa su grafi sintetici."""

import csv
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch_geometric.data import Data

import campaign
import summarize
from benchmark_parallel import sample_candidates
from campaign_store import compatible_sources, completed_runs, read_manifest
from dataset import load_dataset, load_splits, make_loaders
from models.fa import fully_adjacent_edges
from protocol import MODELS, OPERATORS, VARIANTS, digest, protocol, verified_files
from train import build_model


class NCI1ProtocolTests(unittest.TestCase):
    def test_dataset_and_unknown_sources_cannot_be_substituted(self):
        enzymes = dict(protocol=protocol(), sources={"train.py": "a"}, operators="pyg142")
        nci1 = dict(enzymes, protocol=protocol("NCI1"))
        self.assertFalse(compatible_sources(enzymes, nci1))
        self.assertFalse(compatible_sources(nci1, dict(nci1, sources={"train.py": "b"})))
        self.assertFalse(compatible_sources(nci1, dict(nci1, operators="modern")))

    def test_same_grids_different_files_and_balanced_samples(self):
        spec = protocol("NCI1")
        self.assertEqual(spec["dataset"], "NCI1")
        self.assertEqual(set(spec["sha256"]), {"NCI1.zip", "splits/NCI1_splits.json"})
        for name, count, strata in (("graphsage", 72, 12), ("gin", 128, 8)):
            self.assertEqual(spec[name], protocol()[name])
            self.assertEqual(len(spec[name]), count)
            samples = sample_candidates(spec, 24, name)
            groups = Counter((c["batch_size"], c["params"]["num_layers"], c["params"]["hidden_dim"],
                              c["params"].get("aggregation")) for c in samples)
            self.assertEqual(sorted(groups.values()), [24 // strata]*strata)
        with self.assertRaises(ValueError):
            protocol("NCI109")

    def test_selection_only_resume_assessment_and_summary(self):
        # L'assessment viene percorso soltanto con dati sintetici. Il codice
        # della campagna usa le dimensioni, le chiavi e le directory di NCI1.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(redirect_stdout(io.StringIO()))
        spec = protocol("NCI1")
        spec.update(folds=1, epochs=1)
        for model in MODELS:
            spec[model] = spec[model][:2]
        for name in spec["sha256"]:
            path = Path("data") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic " + name.encode())
            spec["sha256"][name] = digest(path)
        graphs = [Data(x=torch.eye(37)[:3], edge_index=torch.tensor([[0, 1], [1, 0]]),
                       y=torch.tensor([k % 2])) for k in range(6)]
        self.enterContext(patch("campaign.protocol", return_value=spec))
        self.enterContext(patch("campaign_store.protocol", return_value=spec))
        self.enterContext(patch("campaign.load_dataset", return_value=graphs))
        self.enterContext(patch("campaign.load_splits", return_value=[([0, 1, 2], [3, 4], [5])]))

        def launch(*args):
            with patch.object(sys, "argv", ["campaign.py", "--dataset", "NCI1", *args]):
                campaign.main()

        root = Path("results/nci1-pyg142")
        launch("--dry-run")
        self.assertFalse(root.exists())
        launch("--max-runs", "1")
        manifest = read_manifest(root)
        self.assertEqual(manifest["protocol"]["dataset"], "NCI1")
        self.assertEqual(manifest["operators"], "pyg142")
        self.assertEqual(sum(map(len, completed_runs(root, manifest).values())), 1)
        launch("--resume", "--selection-only")
        done = completed_runs(root, manifest)
        self.assertEqual(sum(map(len, done.values())), 8)
        self.assertFalse(any("test_acc" in r for g in done.values() for r in g.values()))
        launch("--resume")
        launch("--status")
        self.assertEqual(sum(map(len, completed_runs(root, manifest).values())), 20)
        with patch("campaign.execute", side_effect=AssertionError):
            launch("--resume")
        with patch.object(sys, "argv", ["summarize.py", "--dataset", "NCI1"]):
            summarize.main()
        table = json.loads((root / "table2.json").read_text())
        self.assertEqual((table["dataset"], len(table["series"])), ("NCI1", 4))
        with (root / "table2-folds.csv").open() as stream:
            self.assertEqual([r["dataset"] for r in csv.DictReader(stream)], ["NCI1"]*4)
        self.assertFalse((root / "ENZYMES").exists())
        for mode in ("--status", "--resume"):
            with patch.object(sys, "argv", ["campaign.py", "--dataset", "ENZYMES",
                                            "--output-dir", str(root), mode]):
                with self.assertRaisesRegex(SystemExit, "dataset"):
                    campaign.main()
        Path("data/splits/NCI1_splits.json").write_text("diverso")
        with self.assertRaisesRegex(ValueError, "split"):
            launch("--resume")


@unittest.skipUnless(all((Path("data") / k).is_file() for k in protocol("NCI1")["sha256"]),
                     "Scaricare NCI1 e gli split come nel README")
class NCI1ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        verified_files(protocol("NCI1"))
        cls.graphs = load_dataset("NCI1", force_reload=True)
        cls.splits = load_splits(len(cls.graphs), dataset="NCI1")

    def test_all_graphs_in_tu_order(self):
        with ZipFile("data/NCI1.zip") as archive:
            def read(field):
                with archive.open(f"NCI1/NCI1_{field}.txt") as stream:
                    return np.loadtxt(stream, delimiter=",", dtype=np.int64)
            ids = read("graph_indicator") - 1
            targets = read("graph_labels")
            labels = read("node_labels")
            edges = read("A") - 1
        self.assertEqual((len(targets), len(ids), len(edges)), (4110, 122747, 265506))
        self.assertEqual(set(labels), set(range(1, 38)))
        np.testing.assert_array_equal(np.bincount(targets), [2053, 2057])
        self.assertTrue(np.all(ids[:-1] <= ids[1:]))
        np.testing.assert_array_equal(ids[edges[:, 0]], ids[edges[:, 1]])
        # Gli ID dei nodi nel file sono globali. Raggruppare una sola volta
        # gli archi permette di controllare tutti i grafi in tempo lineare.
        by_graph = [[] for _ in targets]
        offsets = np.r_[0, np.bincount(ids).cumsum()]
        for u, v in edges:
            i = ids[u]
            by_graph[i].append((u-offsets[i], v-offsets[i]))
        one_hot = np.eye(37, dtype=np.float32)
        isolated = 0
        for i, graph in enumerate(self.graphs):
            a, b = offsets[i:i+2]
            self.assertEqual(graph.x.dtype, torch.float32)
            self.assertEqual(graph.y.dtype, torch.long)
            self.assertEqual(graph.y.item(), targets[i])
            np.testing.assert_array_equal(graph.x.numpy(), one_hot[labels[a:b]-1])
            actual = sorted(map(tuple, graph.edge_index.t().tolist()))
            self.assertEqual(actual, sorted(by_graph[i]))
            self.assertTrue(actual)
            self.assertTrue(graph.is_undirected())
            self.assertFalse(graph.has_self_loops())
            isolated += graph.num_nodes - len(set(graph.edge_index.flatten().tolist()))
        self.assertEqual(isolated, 428)

    def test_splits_and_last_batch_for_both_models(self):
        tests = []
        for f, (train, val, test) in enumerate(self.splits):
            n = 412 if f < 3 else 411 if f < 7 else 410
            self.assertEqual((len(train), len(val), len(test)), (4110-370-n, 370, n))
            self.assertEqual(sorted(train+val+test), list(range(4110)))
            tests.extend(test)
        self.assertEqual(sorted(tests), list(range(4110)))
        # 3329 = 26*128 + 1 = 104*32 + 1. BatchNorm di GIN usa i nodi.
        for size in (32, 128):
            train, _, _ = make_loaders(self.graphs, self.splits[3], size, benchmark=True)
            first, *_, last = train
            self.assertEqual((first.num_graphs, last.num_graphs), (size, 1))
            self.assertGreater(last.num_nodes, 1)
            u, v = fully_adjacent_edges(first.batch)
            self.assertTrue(torch.equal(first.batch[u], first.batch[v]))
            self.assertEqual(u.numel(), first.ptr.diff().square().sum().item())
        for model in MODELS:
            params = protocol("NCI1")[model][0]["params"]
            for variant in VARIANTS:
                for operators in OPERATORS:
                    net, opt, _ = build_model(model, variant, params, torch.device("cpu"),
                                              dataset="NCI1", operators=operators)
                    logits = net(last)
                    self.assertEqual(tuple(logits.shape), (1, 2))
                    loss = torch.nn.functional.cross_entropy(logits, last.y)
                    loss.backward()
                    opt.step()
                    self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
