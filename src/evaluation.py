from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance


def lorenz_curve_data(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exposure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    exposure = np.asarray(exposure, dtype=float)

    order = np.argsort(y_pred)
    y_sorted = y_true[order]
    exp_sorted = exposure[order]

    cum_exp = np.cumsum(exp_sorted) / np.sum(exp_sorted)
    cum_claims = np.cumsum(y_sorted * exp_sorted) / np.sum(y_sorted * exp_sorted)

    cum_exp = np.insert(cum_exp, 0, 0.0)
    cum_claims = np.insert(cum_claims, 0, 0.0)
    return cum_exp, cum_claims


def gini_coefficient(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exposure: np.ndarray,
) -> float:
    cum_exp, cum_claims = lorenz_curve_data(y_true, y_pred, exposure)
    auc = float(np.trapezoid(cum_claims, cum_exp))
    return 1.0 - 2.0 * auc


def normalized_gini(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exposure: np.ndarray,
) -> float:
    g_model = gini_coefficient(y_true, y_pred, exposure)
    g_oracle = gini_coefficient(y_true, y_true, exposure)
    return float(g_model / g_oracle) if g_oracle != 0 else 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exposure: np.ndarray,
    family: str = "poisson",
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-9, None)
    exposure = np.asarray(exposure, dtype=float)

    if family == "poisson":
        deviance = float(mean_poisson_deviance(y_true, y_pred, sample_weight=exposure))
    elif family == "gamma":
        deviance = float(mean_gamma_deviance(y_true, y_pred, sample_weight=exposure))
    else:
        raise ValueError("family must be 'poisson' or 'gamma'.")

    total_actual = float(np.sum(y_true * exposure))
    total_expected = float(np.sum(y_pred * exposure))
    ae_ratio = total_actual / total_expected if total_expected > 0 else np.nan

    return {
        "deviance": deviance,
        "gini": gini_coefficient(y_true, y_pred, exposure),
        "normalized_gini": normalized_gini(y_true, y_pred, exposure),
        "ae_ratio": ae_ratio,
    }


def double_lift_table(
    y_true: np.ndarray,
    pred_model_a: np.ndarray,
    pred_model_b: np.ndarray,
    exposure: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "y_true": np.asarray(y_true, dtype=float),
        "pred_a": np.clip(np.asarray(pred_model_a, dtype=float), 1e-9, None),
        "pred_b": np.clip(np.asarray(pred_model_b, dtype=float), 1e-9, None),
        "exposure": np.asarray(exposure, dtype=float),
    })
    df["ratio"] = df["pred_b"] / df["pred_a"]
    df["bin"] = pd.qcut(df["ratio"].rank(method="first"), q=n_bins, labels=False) + 1

    grouped = df.groupby("bin", as_index=False).apply(
        lambda g: pd.Series({
            "exposure": g["exposure"].sum(),
            "actual": np.average(g["y_true"], weights=g["exposure"]),
            "model_a": np.average(g["pred_a"], weights=g["exposure"]),
            "model_b": np.average(g["pred_b"], weights=g["exposure"]),
            "mean_ratio": np.average(g["ratio"], weights=g["exposure"]),
        }),
        include_groups=False,
    )
    return grouped


def plot_double_lift(
    lift_df: pd.DataFrame,
    name_a: str = "GLM",
    name_b: str = "EBM",
    save_path: str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = lift_df["bin"]
    ax.plot(x, lift_df["actual"], marker="o", linewidth=2.2, color="black", label="Actual")
    ax.plot(x, lift_df["model_a"], marker="s", linestyle="--", color="#1a73e8", label=name_a)
    ax.plot(x, lift_df["model_b"], marker="^", linestyle="-", color="#d93025", label=name_b)
    ax.set_xticks(x)
    ax.set_xlabel(f"Decile sorted by ({name_b} / {name_a})")
    ax.set_ylabel("Weighted Average Claim Rate / Cost")
    ax.set_title(f"Double Lift Chart: {name_b} vs {name_a}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig