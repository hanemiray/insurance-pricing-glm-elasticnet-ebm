from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data import (
    get_severity_subset,
    load_raw_fremtpl2,
    prepare_fremtpl2,
    split_data,
)
from src.evaluation import (
    double_lift_table,
    evaluate_predictions,
    plot_double_lift,
)
from src.models import fit_pricing_models, predict_pure_premium

NUMERIC_COLS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CATEGORICAL_COLS = ["Area", "VehBrand", "VehGas", "Region"]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    freq_raw, sev_raw = load_raw_fremtpl2()
    cleaned = prepare_fremtpl2(freq_raw, sev_raw)
    train_df, test_df = split_data(cleaned, test_size=0.2, random_state=42)
    sev_train_df = get_severity_subset(train_df)

    models = fit_pricing_models(
        train_df=train_df,
        sev_train_df=sev_train_df,
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
        random_state=42,
    )

    preds = predict_pure_premium(models, test_df, NUMERIC_COLS, CATEGORICAL_COLS)

    exp_test = test_df["Exposure"].to_numpy(dtype=float)
    y_freq_test = test_df["Frequency"].to_numpy(dtype=float)
    y_pure_test = test_df["PurePremium"].to_numpy(dtype=float)

    rows = []
    for label, freq_key, pure_key in [
        ("GLM (Baseline)", "glm_freq", "glm"),
        ("Elastic Net GLM", "elasticnet_freq", "elasticnet"),
        ("EBM", "ebm_freq", "ebm"),
    ]:
        freq_metrics = evaluate_predictions(y_freq_test, preds[freq_key], exp_test, family="poisson")
        pure_gini = evaluate_predictions(y_pure_test, preds[pure_key], exp_test, family="poisson")["normalized_gini"]
        rows.append({
            "model": label,
            "freq_deviance": freq_metrics["deviance"],
            "freq_norm_gini": freq_metrics["normalized_gini"],
            "freq_ae_ratio": freq_metrics["ae_ratio"],
            "pure_norm_gini": pure_gini,
            "mean_pure_pred": float(preds[pure_key].mean()),
        })

    summary_df = pd.DataFrame(rows)
    print("\n=== Test Set Summary (Pure Premium Actual Mean: {:.2f}) ===".format(y_pure_test.mean()))
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lift_df = double_lift_table(
        y_true=y_freq_test,
        pred_model_a=preds["glm_freq"],
        pred_model_b=preds["ebm_freq"],
        exposure=exp_test,
        n_bins=10,
    )
    lift_path = assets_dir / "double_lift_ebm_vs_glm.png"
    plot_double_lift(lift_df, name_a="GLM", name_b="EBM", save_path=str(lift_path))
    print(f"\nSaved Double Lift chart to: {lift_path}")


if __name__ == "__main__":
    main()