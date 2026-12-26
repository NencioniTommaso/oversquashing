"""Casi sintetici per il confronto Adam. Nessun dataset o risultato pregresso richiesto."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import adam_study as adam
import seed_study as seeds


class AdamTests(unittest.TestCase):
    def test_distance_uses_modern_norm_and_global_step(self):
        new = torch.tensor([3., 4.])
        old = torch.tensor([3., 3.])
        first, second = adam.distances(2, [new, new], [new, old])
        self.assertEqual(first["relative"], 0.)
        self.assertEqual(second, dict(epoch=2, batch=2, step=4, relative=.2, max_abs=1.))

    def test_historical_first_moment_and_native_control(self):
        # Gradienti fissati: dopo la separazione dei pesi la rete non entra nel confronto.
        torch.manual_seed(77)
        initial = torch.randn(256)
        old, new = (torch.nn.Parameter(initial.clone()) for _ in range(2))
        historical = adam.HistoricalAdam([old], lr=.001)
        modern = torch.optim.Adam([new], lr=.001, foreach=False, fused=False)
        m1, m2, v = (torch.zeros_like(initial) for _ in range(3))
        expected_old, expected_new = initial.clone(), initial.clone()
        for step in range(1, 51):
            grad = torch.randn_like(initial)
            old.grad = new.grad = grad
            historical.step()
            modern.step()
            m1 = torch.add(m1 * .9, grad, alpha=1 - .9)
            m2 = torch.lerp(m2, grad, 1 - .9)
            v = torch.addcmul(v * .999, grad, grad, value=1 - .999)
            den = v.sqrt() / ((1 - .999**step)**.5) + 1e-8
            for expected, p, opt, m in ((expected_old, old, historical, m1),
                                        (expected_new, new, modern, m2)):
                expected.addcdiv_(m, den, value=-.001 / (1 - .9**step))
                self.assertTrue(torch.equal(opt.state[p]["exp_avg"], m))
                self.assertTrue(torch.equal(opt.state[p]["exp_avg_sq"], v))
                self.assertTrue(torch.equal(expected, p))
        self.assertFalse(torch.equal(old, new))


class PairedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = dict(batch_size=4, params=dict(num_layers=3, hidden_dim=8,
                      aggregation="add", learning_rate=.001))
        graphs = [Data(x=torch.randn(n, 21), edge_index=torch.tensor([[0, 1], [1, 0]]),
                       y=torch.tensor([n % 6])) for n in range(2, 18)]
        split = range(11), range(11, 16)
        self.train, self.val = graphs[:11], graphs[11:]
        weights, _ = seeds.reference(13, config, split, 12)
        _, orders = seeds.reference(12, config, split, 12)
        _, fixed = seeds.reference(11, config, split, 12)
        self.controls = dict(initial={13: weights}, train={12: torch.stack([x for x, _ in orders])},
                             val=torch.stack([y for _, y in fixed]))
        self.study = dict(config=config, device="cpu", study_id="test", epochs=12, patience=500,
                          horizon=12, initial_hashes={"13": seeds.fingerprint(weights.values())})
        self.key = ("test", "fa", 13, 12)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fit(self, folder, stop=lambda: False):
        folder.mkdir(exist_ok=True)
        adam.fit_pair(folder, self.study, self.key, {}, self.controls, self.train, self.val, stop)

    def test_replay_matches_previous_seed_study(self):
        self.fit(self.root)
        model, opt = seeds.new_model(self.study["config"])
        model.load_state_dict(self.controls["initial"][13])
        job = dict(train=self.controls["train"][12], val=self.controls["val"])
        ref = self.root / "ref"
        ref.mkdir()
        seeds.fit(ref, self.study, dict(init=13, order=12), model, opt, job,
                  self.train, self.val, lambda: False)
        for log in adam.LOGS:
            self.assertEqual((self.root / "modern" / log).read_bytes(), (ref / log).read_bytes())
        metrics = adam.run_metrics(self.root / "modern", self.study, self.controls, "fa", 13, 12, "modern")
        self.assertEqual(metrics["epochs"], 12)
        with (self.root / "distance.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        self.assertTrue(any(float(r["relative"]) > 0 for r in rows))

    def test_joint_resume_discards_only_uncommitted_epochs(self):
        full, interrupted = self.root / "full", self.root / "partial"
        self.fit(full)
        stop = iter([False]*11 + [True])
        with self.assertRaises(KeyboardInterrupt):
            self.fit(interrupted, lambda: next(stop))
        check = torch.load(interrupted / "resume.pt", weights_only=True)
        self.assertEqual([check[m]["epoch"] for m in adam.METHODS], [10, 10])
        self.fit(interrupted)
        for name in adam.ARTIFACTS:
            if name.endswith(".csv"):
                self.assertEqual((full / name).read_bytes(), (interrupted / name).read_bytes())
        for method in adam.METHODS:
            a, b = [torch.load(root / "resume.pt", weights_only=True)[method] for root in (full, interrupted)]
            for field in ("key", "operators"):
                self.assertEqual(a["best"].pop(field), b["best"].pop(field))
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_independent_patience_ties_and_resume_with_one_inactive(self):
        self.study.update(patience=2, horizon=2)
        # Storico si ferma a 3. Moderno pareggia a 3, quindi si ferma a 5.
        stop = iter([False, False, False, True])
        with patch("adam_study.evaluate", side_effect=[(1, a) for a in (.6, .6, .5, .5, .6, .5)]):
            with self.assertRaises(KeyboardInterrupt):
                self.fit(self.root, lambda: next(stop))
        with patch("adam_study.evaluate", side_effect=[(1, .4), (1, .3)]):
            self.fit(self.root)
        state = torch.load(self.root / "resume.pt", weights_only=True)
        self.assertEqual([(state[m]["epoch"], state[m]["best"]["epoch"]) for m in adam.METHODS],
                         [(5, 3), (3, 1)])
        self.assertEqual(adam.distance_metrics(self.root, 3, 3)["common_steps"], 9)
        with self.assertRaisesRegex(ValueError, "incompleto"):
            adam.distance_metrics(self.root, 5, 3)

    def test_corrupt_completed_pair_is_rejected(self):
        folder = seeds.location(self.root / "base", 13, 12)
        folder.mkdir(parents=True)
        self.key = ("test", "base", 13, 12)
        self.fit(folder)
        files = {name: adam.digest(folder / name) for name in adam.ARTIFACTS}
        adam.write_json(folder / "run.json", dict(key=self.key, files=files, status="COMPLETED"))
        adam.read_record(self.root, self.study, "base", 13, 12, verify=True)
        (folder / "distance.csv").write_text("parziale")
        with self.assertRaisesRegex(ValueError, "alterato"):
            adam.read_record(self.root, self.study, "base", 13, 12, verify=True)

    def test_summary_checks_reference_and_is_verifiable_without_source_archive(self):
        # Una singola cella per variante basta per controllare i segni dei contrasti.
        pairs = (("base", 13, 12), ("fa", 13, 12))
        c = self.controls
        for i in seeds.SEEDS:
            c["initial"][i], c["train"][i] = c["initial"][13], c["train"][12]
        self.study.update(epochs=3, horizon=3, validation_hash=seeds.fingerprint([c["val"]]),
                          initial_hashes={str(i): seeds.fingerprint(c["initial"][i].values()) for i in seeds.SEEDS},
                          order_hashes={str(i): seeds.fingerprint([c["train"][i]]) for i in seeds.SEEDS})
        adam.save_state(self.root / "controls.pt", c)
        for v, i, j in pairs:
            self.key = ("test", v, i, j)
            folder = seeds.location(self.root / v, i, j)
            folder.mkdir(parents=True)
            scores = (.5, .6) if v == "base" else (.7, .4)
            with patch("adam_study.evaluate", side_effect=[(1, a) for a in scores] * 3):
                self.fit(folder)
            files = {name: adam.digest(folder / name) for name in adam.ARTIFACTS}
            adam.write_json(folder / "run.json", dict(key=self.key, files=files, status="COMPLETED"))
        logs = {name: files[f"modern/{name}"] for name in adam.LOGS}
        self.study["reference"] = dict(logs={"13-12": logs})
        with patch.object(adam, "PAIRS", pairs):
            summary = adam.summarize(self.root, self.study)
            self.assertTrue(summary["pairs"][1]["replay_matches"])
            self.assertEqual(summary["contrasts"]["fa_minus_base"]["delta_val_pp"], -40)
            self.assertEqual(adam.summarize(self.root, self.study, verify_only=True), summary)
            (self.root / "paired.csv").write_text("parziale")
            with self.assertRaisesRegex(ValueError, "Tabella incoerente"):
                adam.summarize(self.root, self.study, verify_only=True)
