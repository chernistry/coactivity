"""Offline synthetic controls for joint GRU and TCN forecasts."""

import json
import unittest
from functools import partial

import numpy as np
import torch
from neural import _TCN, fit_net
from torch.nn import functional as F


class TestNeural(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(620)
        n = 960
        self.seq = rng.normal(size=(n, 16, 8))
        self.context = rng.normal(size=(n, 5))
        self.y = 2 * (self.seq[:, -1, 0] > 0) + (self.context[:, 0] > 0)
        self.train = np.arange(n) < 640
        self.valid = (np.arange(n) >= 640) & (np.arange(n) < 800)

    def test_replay_checkpoint_and_test_isolation(self):
        for kind in ("gru", "tcn"):
            with self.subTest(kind=kind):
                seq, context, y = self.seq.copy(), self.context.copy(), self.y.copy()

                run = partial(
                    fit_net,
                    kind,
                    seq,
                    context,
                    y,
                    self.train,
                    self.valid,
                    seed=71,
                    epochs=3,
                )

                rng = torch.get_rng_state()
                probs, info = run()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(probs.shape, (len(y), 4))
                self.assertTrue(np.isfinite(probs).all() and (probs >= 0).all())
                np.testing.assert_allclose(probs.sum(1), 1, rtol=1e-12)
                json.dumps(info, allow_nan=False)
                self.assertGreater(info["parameters"], 0)
                self.assertEqual(info["seed"], 71)
                risks = info["validation"]
                self.assertEqual(len(risks), 3)
                self.assertEqual(info["best_epoch"], np.argmin(risks) + 1)
                diff = probs[self.valid, 3] - (y[self.valid] == 3)
                self.assertAlmostEqual(np.mean(diff**2), min(risks), places=7)

                replay, record = run()
                self.assertEqual(info, record)
                np.testing.assert_array_equal(probs, replay)
                seen = self.train | self.valid
                seq[~seen] *= -7
                context[~seen] += 50
                y[~seen] = (y[~seen] + 1) % 4
                changed, record = run()
                self.assertEqual(info, record)
                np.testing.assert_array_equal(probs[seen], changed[seen])

    def test_tcn_matches_full_left_padded_convolutions(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(83)
            net = _TCN()
            x = torch.tensor(self.seq[:4], dtype=torch.float32)
            full = net.project(x).transpose(1, 2)
            for d, layer in zip((1, 2, 4, 8), net.layers, strict=True):
                width = layer.out_features
                kernel = layer.weight.view(width, 2, width).transpose(1, 2)
                conv = F.conv1d(F.pad(full, (d, 0)), kernel, layer.bias, dilation=d)
                full = full + F.silu(conv)
            torch.testing.assert_close(net(x), full[:, :, -1])

    def test_reject_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_net("gru", self.seq, self.context, self.y, self.train, self.train)


if __name__ == "__main__":
    unittest.main()
