"""Unit tests for src/evaluate.py."""

import unittest
import numpy as np
import pandas as pd
from src.evaluate import compute_uplift_curve, compute_qini_score, uplift_by_decile


class TestEvaluateModule(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 1000
        self.w = np.random.binomial(1, 0.5, size=n)
        self.true_tau = np.linspace(0.2, -0.1, n)
        base_rate = 0.1
        y_prob = np.clip(base_rate + self.w * self.true_tau, 0.0, 1.0)
        self.y = np.random.binomial(1, y_prob)

    def test_compute_uplift_curve_endpoints(self):
        df_curve = compute_uplift_curve(self.y, self.w, self.true_tau, n_bins=10)

        self.assertEqual(len(df_curve), 11)
        self.assertEqual(df_curve["fraction"].iloc[0], 0.0)
        self.assertEqual(df_curve["fraction"].iloc[-1], 1.0)
        self.assertEqual(df_curve["n_population"].iloc[-1], len(self.y))
        self.assertEqual(df_curve["qini_gain"].iloc[0], 0.0)

    def test_qini_score_ordering(self):
        # Perfect model (true tau ranking) should achieve high positive Qini
        qini_good = compute_qini_score(self.y, self.w, self.true_tau)

        # Inverted model (targeting worst uplift first) should achieve negative Qini
        qini_bad = compute_qini_score(self.y, self.w, -self.true_tau)

        # Random noise model
        np.random.seed(123)
        random_scores = np.random.uniform(0, 1, size=len(self.y))
        qini_rand = compute_qini_score(self.y, self.w, random_scores)

        self.assertGreater(qini_good, qini_rand)
        self.assertGreater(qini_good, 0.0)
        self.assertLess(qini_bad, 0.0)

    def test_uplift_by_decile_structure(self):
        df_dec = uplift_by_decile(self.y, self.w, self.true_tau, n_bins=10)

        self.assertEqual(len(df_dec), 10)
        self.assertEqual(df_dec["n_total"].sum(), len(self.y))
        self.assertTrue((df_dec["treated_rate"] >= 0.0).all() and (df_dec["treated_rate"] <= 1.0).all())
        self.assertTrue((df_dec["control_rate"] >= 0.0).all() and (df_dec["control_rate"] <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
