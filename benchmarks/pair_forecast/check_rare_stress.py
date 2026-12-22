"""Standalone tests for simulation only. No fitted model or scoring imports."""

import unittest
from unittest.mock import Mock

import numpy as np

from rare_stress import CASES, STREAMS, eligible, simulate


def forced_target(name, n, innovation):
    """Change just the final innovation, preserving all subsequent RNG draws."""
    rng = np.random.default_rng(731)
    controlled = Mock(wraps=rng)

    def draws(shape):
        u = rng.random(shape)
        if shape == (n, 65):
            u[:, -1] = innovation
        return u

    controlled.random.side_effect = draws
    return simulate(name, controlled, n)


class StressTests(unittest.TestCase):
    def test_protocol_and_causality(self):
        self.assertEqual(STREAMS, 4096)
        self.assertEqual([v[0] for v in CASES.values()], list(range(930101, 930107)))
        n = 256
        for name in CASES:
            with self.subTest(name=name):
                x, y, q = forced_target(name, n, 0.0)
                other, z, other_q = forced_target(name, n, 0.99)
                self.assertEqual(x.shape, (n, 64))
                self.assertEqual(q.shape, (n,))
                self.assertEqual(y.shape, (n,))
                self.assertTrue(((q > 0) & (q < 1)).all())
                self.assertTrue(((x == 0) | (x == 1) | np.isnan(x)).all())
                np.testing.assert_array_equal(y, 1)
                np.testing.assert_array_equal(z, 0)
                np.testing.assert_array_equal(other, x)
                np.testing.assert_array_equal(other_q, q)
                np.testing.assert_array_equal(eligible(x), eligible(other))
                # An intermediate innovation must be judged against the
                # actual oracle probability, including latent rates.
                u = np.linspace(0, 0.05, n)
                _, target, _ = forced_target(name, n, u)
                np.testing.assert_array_equal(target, u < q)

    def test_oracles(self):
        n = 1024
        for name, p in (("rare", 0.0064), ("selective_gaps", 0.012), ("common", 0.25)):
            _, _, q = simulate(name, np.random.default_rng(41), n)
            np.testing.assert_array_equal(q, p)
        x, _, q = simulate("markov", np.random.default_rng(42), n)
        self.assertEqual(set(x[:, -1]), {0, 1})
        np.testing.assert_array_equal(q, np.where(x[:, -1] == 1, 0.7, 0.002))
        _, _, q = simulate("seasonal", np.random.default_rng(43), n)
        phase = np.random.default_rng(43).integers(0, 12, n)
        np.testing.assert_array_equal(q, np.where((64 + phase) % 12 == 0, 0.06, 0.001))
        _, _, q = simulate("heterogeneous", np.random.default_rng(44), n)
        log_p = np.random.default_rng(44).uniform(np.log(0.0005), np.log(0.04), n)
        np.testing.assert_allclose(np.log(q), log_p)

    def test_selective_mask_and_elapsed_blocks(self):
        # Alternate hits and misses. The first row loses only hits outside
        # the block, the second only the block, and the third all history.
        rng = Mock()
        u = np.tile([0, 0.5], (3, 33))[:, :65]
        hide = np.broadcast_to(np.array([[0.5], [0.95], [0.05]]), (3, 64))
        rng.random.side_effect = [u, hide]
        rng.integers.side_effect = [
            np.array([[4], [8], [40]]),
            np.array([[7], [56], [0]]),
        ]
        x, y, q = simulate("selective_gaps", rng, 3)
        expected = (u[:, :64] == 0).astype(float)
        expected[0, ::2] = np.nan
        expected[0, 7:11] = np.nan
        expected[1, 56:] = np.nan
        expected[2] = np.nan
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_array_equal(y, 1)
        np.testing.assert_array_equal(q, 0.012)

    def test_support_boundaries(self):
        x = np.full((5, 64), np.nan)
        x[:3, :31] = 0
        x[0, 56] = 0  # exactly 32 resolved, including oldest recent slot
        x[1, 55] = 1  # enough support but outside the last eight
        x[2, 0], x[2, -1] = np.nan, 1  # recent but only 31 resolved
        x[3] = 0
        np.testing.assert_array_equal(eligible(x), [True, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
