"""Selezioni indipendenti, riuso dei soli finali identici e ripresa del piano A."""

import io
import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import replicate_graphsage as rep
from campaign_store import completed_runs, new_manifest, read_manifest
from experiment_log import write_json
from protocol import digest, groups, protocol


class ReplicasTests(unittest.TestCase):
    def test_schedule_and_reuse_across_folds(self):
        spec = protocol()
        records = {11: {}, 12: {}, 13: {}}
        # Fold 0 invariato, 1 condiviso da 12 e 13, 2 con tre vincitori distinti.
        for seed, first in [(11, [55, 55, 55]), (12, [55, 57, 57]), (13, [55, 57, 51])]:
            for group in groups(spec, "graphsage", "fa"):
                best = (first + [51] * 7)[group[2]]
                records[seed][group] = {
                    (c, seed): dict(candidate=c, stage="selection", val_acc=float(c == best))
                    for c in range(1, 73)
                }
                if seed == 11:
                    for variant in ["fa", "base"]:
                        other = ("graphsage", variant, group[2])
                        rows = records[11][other] = dict(records[11][group])
                        for final in spec["final_seeds"]:
                            rows[best, final] = dict(stage="assessment", candidate=best, test_acc=.6, train_acc=.9)
        plan = rep.final_plan(spec, records)
        self.assertEqual(len(plan), 30)
        self.assertEqual([r["finals_from"] for r in plan[20:23]], [11, 12, 13])
        for seed, expected in [(12, 6), (13, 3)]:
            jobs = rep.final_jobs(spec, plan, seed, records[seed])
            self.assertEqual(len(jobs), expected)
            for group, candidate, final in jobs:
                cid = candidate["candidate"]
                records[seed][group][cid, final] = dict(stage="assessment", candidate=cid,
                                                       test_acc=.7, train_acc=.9)
            self.assertFalse(rep.final_jobs(spec, plan, seed, records[seed]))
        result = rep.comparison(spec, records, plan)
        self.assertEqual(len(result["folds"]), 30)
        for row, expected in zip(result["series"], [60., 62., 62.], strict=True):
            self.assertAlmostEqual(row["test_mean_pct"], expected)
        self.assertEqual(len(records[13]["graphsage", "fa", 1]), 72)
        del records[12]["graphsage", "fa", 0][2, 12]
        with self.assertRaisesRegex(ValueError, "incompleta"):
            rep.final_plan(spec, records)

    def test_resume_and_read_only_status(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(redirect_stdout(io.StringIO()))
        spec = protocol()
        spec.update(folds=1, epochs=1)
        # I due candidati identici forzano lo stesso spareggio nelle tre selezioni.
        spec["graphsage"] = [dict(spec["graphsage"][0], candidate=n) for n in (1, 2)]
        for name in spec["sha256"]:
            path = Path("data") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
            spec["sha256"][name] = digest(path)
        self.enterContext(patch("campaign_store.protocol", return_value=spec))
        graph = Data(x=torch.ones(2, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     y=torch.tensor([1]))
        self.enterContext(patch.object(rep, "load_enzymes", return_value=[graph] * 600))
        split = (range(486), range(486, 540), range(540, 600))
        self.enterContext(patch.object(rep, "load_splits", return_value=[split]))
        source, root = Path("original"), Path("replicas")
        source.mkdir()
        saved = new_manifest(torch.device("cpu"), 1, "pyg142")
        write_json(source / "campaign.json", saved)
        jobs = [(g, c, 11) for g in groups(spec, "graphsage") for c in spec["graphsage"]]
        jobs += [(g, spec["graphsage"][1], s) for g in groups(spec, "graphsage")
                 for s in spec["final_seeds"]]
        rep.train(source, saved, jobs, 1)
        args = ["--source", str(source), "--output-dir", str(root), "--workers", "1"]
        rep.main([*args, "--dry-run"])
        self.assertFalse(root.exists())
        train = rep.train

        def interrupt(folder, manifest, jobs, workers):
            train(folder, manifest, jobs[:1], workers)
            raise KeyboardInterrupt

        with patch.object(rep, "train", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            rep.main(args)
        with patch.object(rep, "train", side_effect=AssertionError):
            rep.main([*args, "--status"])
        self.assertFalse((root / "winners.json").exists())
        self.assertEqual(len(list(root.rglob("summary.json"))), 1)
        rep.main([*args, "--resume"])
        report = json.loads((root / "comparison.json").read_text())
        self.assertEqual([r["finals_from"] for r in report["folds"]], [11, 11, 11])
        self.assertEqual(len(set(report["campaigns"].values())), 3)
        for seed in rep.SEEDS:
            folder = root / f"seed-{seed}"
            done = completed_runs(folder, read_manifest(folder))
            self.assertEqual(set(done["graphsage", "fa", 0]), {(1, seed), (2, seed)})
        with patch.object(rep, "train", side_effect=AssertionError):
            rep.main([*args, "--resume"])
            rep.main([*args, "--status"])
        self.assertEqual(len(list(root.rglob("summary.json"))), 4)
        self.assertEqual(read_manifest(source), saved)
        with self.assertRaisesRegex(ValueError, "threads"):
            rep.main([*args, "--resume", "--threads", "2"])
