import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.data import get_severity_subset, large_loss_loading, prepare_fremtpl2, reconcile_claims
from src.evaluation import bootstrap_gini, double_lift_table, evaluate_predictions
from src.models import fit_pricing_models, predict_pure_premium


def make_raw_data(n: int = 3000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    freq = pd.DataFrame({
        "IDpol": np.arange(n),
        "Exposure": rng.uniform(0.05, 1.0, n),
        "DrivAge": rng.integers(18, 90, n),
        "BonusMalus": rng.integers(50, 150, n),
        "Area": rng.choice(["A", "B", "C"], n),
        "VehBrand": rng.choice(["B1", "B2"], n),
        "VehGas": rng.choice(["Regular", "Diesel"], n),
        "Region": rng.choice(["R1", "R2"], n),
    })
    rate = 0.02 * np.exp((freq["BonusMalus"] - 50) / 35)
    freq["ClaimNb"] = rng.poisson(rate * freq["Exposure"])
    ids = np.repeat(freq["IDpol"], freq["ClaimNb"])
    sev = pd.DataFrame({"IDpol": ids, "ClaimAmount": rng.gamma(1.5, 1000.0, len(ids))})
    return freq, sev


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

    def test_unmatched_claims_and_loading(self):
        freq = pd.DataFrame({"IDpol": [1, 2, 3], "Exposure": [1.0] * 3, "ClaimNb": [1, 2, 1]})
        sev = pd.DataFrame({"IDpol": [1, 3, 9], "ClaimAmount": [100.0, 500.0, 50.0]})
        rec = reconcile_claims(freq, sev)
        self.assertEqual(rec["claims_without_amount"], 2)
        self.assertAlmostEqual(rec["share_without_amount"], 0.5)
        self.assertEqual(rec["sev_rows_without_policy"], 1)

        cleaned = prepare_fremtpl2(freq, sev, max_claim_amount=200.0)
        self.assertEqual(cleaned["ClaimNb"].tolist(), [1.0, 0.0, 1.0])
        self.assertAlmostEqual(large_loss_loading(cleaned), 600.0 / 300.0)

    def test_non_positive_predictions_warn(self):
        with self.assertWarns(UserWarning):
            evaluate_predictions([0.0, 1.0], [-0.1, 0.5], [1.0, 1.0])

    def test_bootstrap_gini(self):
        rng = np.random.default_rng(1)
        risk = rng.uniform(0.05, 1.0, 2000)
        y = rng.poisson(risk).astype(float)
        preds = {"good": risk, "noise": rng.uniform(size=2000)}
        ci = bootstrap_gini(y, preds, np.ones(2000), baseline="noise", n_boot=100).set_index("model")
        self.assertTrue((ci["ci_low"] <= ci["gini"]).all() and (ci["gini"] <= ci["ci_high"]).all())
        self.assertGreater(ci.loc["good", "diff_low"], 0.0)
        self.assertEqual(ci.loc["noise", "diff_high"], 0.0)

    def test_fitted_models_predict_positive_premiums(self):
        df = prepare_fremtpl2(*make_raw_data())
        num, cat = ["DrivAge", "BonusMalus"], ["Area", "VehBrand", "VehGas", "Region"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            models = fit_pricing_models(df, get_severity_subset(df), num, cat)
        for name, pred in predict_pure_premium(models, df, num, cat).items():
            with self.subTest(prediction=name):
                self.assertTrue(np.isfinite(pred).all())
                self.assertTrue((pred > 0).all())


if __name__ == "__main__":
    unittest.main()
