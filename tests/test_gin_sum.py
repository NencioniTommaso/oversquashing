"""Controlli sintetici della restrizione della griglia, senza usare ENZYMES."""

import unittest

from gin_sum import select
from protocol import protocol
from summarize import summarize


class GinSumTests(unittest.TestCase):
    def setUp(self):
        self.spec = protocol()
        self.source = {}
        self.changed = {1, 5, 8}
        for fold in range(10):
            records = {}
            for c in self.spec["gin"]:
                cid = c["candidate"]
                # Due candidati con somma a pari merito. Vince l'ID maggiore.
                score = .7 if cid in (13, 39) else .5
                if fold in self.changed and cid == 51:
                    score = .8
                records[cid, 11] = dict(candidate=cid, stage="selection", val_acc=score)
            old = 51 if fold in self.changed else 39
            for seed in self.spec["final_seeds"]:
                records[old, seed] = dict(candidate=old, stage="assessment",
                                           train_acc=.9, test_acc=.6 if old == 39 else 1.)
            self.source["gin", "base", fold] = records

    def test_selects_by_validation_and_preserves_original_ids(self):
        restricted, plan, records, jobs = select(self.spec, self.source)
        self.assertEqual(len(restricted["gin"]), 64)
        self.assertTrue(all(c["params"]["pooling"] == "sum" for c in restricted["gin"]))
        self.assertEqual(len(self.spec["gin"]), 128)
        self.assertEqual({r["fold"] for r in plan if not r["reuse"]}, self.changed)
        self.assertEqual(len(jobs), 9)
        self.assertEqual({(g[2], c["candidate"], seed) for g, c, seed in jobs},
                         {(f, 39, s) for f in self.changed for s in (21, 22, 23)})
        for group, rows in records.items():
            self.assertNotIn((51, 11), rows)
            self.assertNotIn((51, 21), rows)
            self.assertEqual(len(rows), 64 if group[2] in self.changed else 67)

    def test_summary_requires_all_thirty_finals_and_weights_folds_equally(self):
        restricted, _, records, jobs = select(self.spec, self.source)
        with self.assertRaises(ValueError):
            summarize(restricted, records, "gin", "base")
        for group, candidate, seed in jobs:
            cid = candidate["candidate"]
            records[group][cid, seed] = dict(candidate=cid, stage="assessment",
                                             train_acc=.9, test_acc={21: .7, 22: .8, 23: .9}[seed])
        report = summarize(restricted, records, "gin", "base")
        self.assertEqual(len(report["folds"]), 10)
        self.assertAlmostEqual(report["series"][0]["test_mean_pct"], 66.)
        self.assertAlmostEqual(report["series"][0]["test_std_pct"], 84 ** .5)


if __name__ == "__main__":
    unittest.main()
