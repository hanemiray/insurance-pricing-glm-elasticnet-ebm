import unittest
import numpy as np
import pandas as pd

from src.data import get_severity_subset, prepare_fremtpl2
from src.evaluation import double_lift_table, evaluate_predictions


class TestPricingPipeline(unittest.TestCase):
    def test_prepare_prevents_exposure_duplication(self):
        freq = pd.DataFrame({
            "IDpol": [1, 2],
            "Exposure": [0.5, 1.0],
            "ClaimNb": [1, 0],
            "Area": ["A", "B"],
            "VehBrand": ["B1", "B2"],
            "VehGas": ["Regular", "Diesel"],
            "Region": ["R1", "R2"],
        })
        sev = pd.DataFrame({
            "IDpol": [1, 1],
            "ClaimAmount": [100.0, 250.0],
        })
        cleaned = prepare_fremtpl2(freq, sev)
        self.assertEqual(len(cleaned), 2)
        self.assertAlmostEqual(cleaned["Exposure"].sum(), 1.5)
        self.assertAlmostEqual(cleaned.loc[cleaned["IDpol"] == 1, "ClaimAmount"].iloc[0], 350.0)

    def test_severity_subset_filters_positive_claims(self):
        df = pd.DataFrame({
            "ClaimNb": [0.0, 1.0, 2.0],
            "ClaimAmount": [0.0, 500.0, 1000.0],
        })
        sev_df = get_severity_subset(df)
        self.assertEqual(len(sev_df), 2)
        self.assertTrue((sev_df["Severity"] > 0).all())

    def test_evaluation_ae_and_gini_bounds(self):
        rng = np.random.default_rng(42)
        y = rng.poisson(0.08, 500).astype(float)
        w = np.ones(500)
        pred = np.full(500, y.mean())
        metrics = evaluate_predictions(y, pred, w, family="poisson")
        self.assertAlmostEqual(metrics["ae_ratio"], 1.0, places=5)
        self.assertTrue(-1.0 <= metrics["normalized_gini"] <= 1.0)

        lift = double_lift_table(y, pred, np.clip(pred * 1.1, 1e-6, None), w, n_bins=5)
        self.assertEqual(len(lift), 5)


if __name__ == "__main__":
    unittest.main()