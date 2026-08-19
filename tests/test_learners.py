"""Unit tests for src/learners.py."""

import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from src.learners import SLearner, TLearner, XLearner


class TestLearnersModule(unittest.TestCase):
    def setUp(self):
        """Generate synthetic causal dataset with known ground truth heterogeneous effect."""
        np.random.seed(42)
        n = 1000
        p = 5
        self.X = np.random.normal(0, 1, size=(n, p))
        self.w = np.random.binomial(1, 0.5, size=n)

        base_logits = -1.5 + 0.5 * self.X[:, 0] - 0.3 * self.X[:, 1]
        self.tau_true = 0.05 + 0.08 * (self.X[:, 0] > 0).astype(float)

        y0_prob = 1.0 / (1.0 + np.exp(-base_logits))
        y1_prob = np.clip(y0_prob + self.tau_true, 0.0, 1.0)
        self.y = np.where(self.w == 1, np.random.binomial(1, y1_prob), np.random.binomial(1, y0_prob))

    def test_s_learner(self):
        s_learner = SLearner(base_estimator=LogisticRegression(max_iter=1000, random_state=42), is_classification=True)
        s_learner.fit(self.X, self.y, self.w)

        tau_pred = s_learner.predict_uplift(self.X)
        self.assertEqual(len(tau_pred), len(self.X))
        self.assertFalse(np.isnan(tau_pred).any())

        y0_pred, y1_pred = s_learner.predict_counterfactuals(self.X)
        self.assertTrue((y1_pred >= 0.0).all() and (y1_pred <= 1.0).all())
        self.assertTrue((y0_pred >= 0.0).all() and (y0_pred <= 1.0).all())
        self.assertTrue(np.allclose(tau_pred, y1_pred - y0_pred))

    def test_t_learner(self):
        t_learner = TLearner(base_estimator=LogisticRegression(max_iter=1000, random_state=42), is_classification=True)
        t_learner.fit(self.X, self.y, self.w)

        tau_pred = t_learner.predict_uplift(self.X)
        self.assertEqual(len(tau_pred), len(self.X))
        self.assertFalse(np.isnan(tau_pred).any())

        y0_pred, y1_pred = t_learner.predict_counterfactuals(self.X)
        self.assertTrue(np.allclose(tau_pred, y1_pred - y0_pred))

    def test_x_learner(self):
        x_learner = XLearner(
            base_estimator=LogisticRegression(max_iter=1000, random_state=42),
            effect_estimator=Ridge(alpha=1.0),
            propensity_estimator=LogisticRegression(max_iter=1000, random_state=42),
            is_classification=True,
        )
        x_learner.fit(self.X, self.y, self.w)

        tau_pred = x_learner.predict_uplift(self.X)
        self.assertEqual(len(tau_pred), len(self.X))
        self.assertFalse(np.isnan(tau_pred).any())

        propensity_pred = x_learner.predict_propensity(self.X)
        self.assertTrue((propensity_pred >= 0.0).all() and (propensity_pred <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
