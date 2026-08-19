"""Unit tests for src/data.py."""

import unittest
import numpy as np
import pandas as pd
from src.data import load_hillstrom, download_file


class TestDataModule(unittest.TestCase):
    def test_load_hillstrom_two_arm_shape_and_balance(self):
        """Verify Hillstrom 2-arm loader returns correct row count and balanced treatment arms."""
        X, y, w, df = load_hillstrom(
            subset_arms=["Womens E-Mail", "No E-Mail"],
            encode_categoricals=True,
            return_X_y_w=True,
            outcome_col="visit",
        )

        # Exact counts: Womens E-Mail (21,387) + No E-Mail (21,306) = 42,693 total
        self.assertEqual(len(df), 42693)
        self.assertEqual(len(X), 42693)
        self.assertEqual(len(y), 42693)
        self.assertEqual(len(w), 42693)

        # Check treatment values are binary (0 and 1)
        self.assertEqual(set(np.unique(w)), {0, 1})
        self.assertEqual((w == 1).sum(), 21387)
        self.assertEqual((w == 0).sum(), 21306)

        # Verify outcomes are binary 0/1
        self.assertTrue(set(np.unique(y)).issubset({0, 1}))

        # Check feature matrix is numeric and has no NaNs
        self.assertEqual(X.isna().sum().sum(), 0)
        self.assertTrue(np.issubdtype(X.dtypes.iloc[0], np.number))

    def test_load_hillstrom_three_arm(self):
        """Verify loading full 3-arm dataset gives 64,000 rows."""
        df = load_hillstrom(subset_arms=None, encode_categoricals=False)
        self.assertEqual(len(df), 64000)
        self.assertEqual(set(df["segment"].unique()), {"Mens E-Mail", "Womens E-Mail", "No E-Mail"})


if __name__ == "__main__":
    unittest.main()
