import unittest

import numpy as np

from adaptive import fit_policy, route
from review import decision, upper95


class Decisions(unittest.TestCase):
    def test_same_vote_different_risk(self):
        weak = decision([[0.51, 0.49]] * 6, 0.25)
        strong = decision([[0.99, 0.01]] * 6, 0.25)
        self.assertEqual(weak["prediction"], strong["prediction"])
        self.assertTrue(weak["review"])
        self.assertFalse(strong["review"])
        self.assertAlmostEqual(weak["mi"], 0.0)

    def test_disagreement(self):
        self.assertGreater(decision([[1, 0], [0, 1]], 0.5)["mi"], 0.69)
        with self.assertRaises(ValueError):
            decision([[0.1, 0.1]], 0.5)

    def test_stops_requesting_predictions(self):
        seen = []

        def draw(m, ids):
            seen.append(ids.tolist())
            return np.array([[0.999, 0.001], [0.5, 0.5]])[ids]

        p, n, review = route(draw, 2, 2, (np.ones(4), np.full(4, 0.90)))
        self.assertEqual(seen, [[0, 1]] + [[1]] * 9)
        np.testing.assert_array_equal(n, [1, 10])
        np.testing.assert_array_equal(review, [False, True])
        np.testing.assert_allclose(p.sum(1), 1)

    def test_cost(self):
        draws = np.tile([[[0.8, 0.2], [0.2, 0.8], [0.6, 0.4]]], (10, 1, 1))
        self.assertAlmostEqual(
            fit_policy(draws, np.array([0, 1, 1]), 0.05)[1][-1], 0.95
        )
        self.assertAlmostEqual(fit_policy(draws, np.array([0, 1, 1]), 0.2)[1][-1], 0.8)
        self.assertGreater(upper95(0, 36), 0.07)

    def test_no_peeking(self):
        def draw(m, ids):
            self.assertEqual(m, 1)
            return np.tile([0.99, 0.01], (len(ids), 1))

        self.assertTrue(
            (route(draw, 3, 2, (np.ones(4), np.full(4, 0.9)))[1] == 1).all()
        )
