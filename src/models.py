from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


@dataclass
class PricingModels:
    freq_glm: object
    sev_glm: object
    freq_elasticnet: object
    sev_elasticnet: object
    freq_ebm: object
    sev_ebm: object
    preprocessor: ColumnTransformer


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])


def _try_import_glum():
    try:
        from glum import GeneralizedLinearRegressor
        return GeneralizedLinearRegressor
    except ImportError:
        return None


def _try_import_ebm():
    try:
        from interpret.glassbox import ExplainableBoostingRegressor
        return ExplainableBoostingRegressor
    except ImportError:
        return None


def fit_pricing_models(
    train_df: pd.DataFrame,
    sev_train_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int = 42,
) -> PricingModels:
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    X_train_proc = preprocessor.fit_transform(train_df[numeric_cols + categorical_cols])
    y_freq = train_df["Frequency"].to_numpy(dtype=float)
    w_freq = train_df["Exposure"].to_numpy(dtype=float)

    X_sev_proc = preprocessor.transform(sev_train_df[numeric_cols + categorical_cols])
    y_sev = sev_train_df["Severity"].to_numpy(dtype=float)
    w_sev = sev_train_df["ClaimNb"].to_numpy(dtype=float)

    # Baseline GLMs (very small alpha for numerical stability)
    freq_glm = PoissonRegressor(alpha=1e-6, max_iter=2000, tol=1e-6).fit(X_train_proc, y_freq, sample_weight=w_freq)
    sev_glm = GammaRegressor(alpha=1e-6, max_iter=2000, tol=1e-6).fit(X_sev_proc, y_sev, sample_weight=w_sev)

    # Elastic Net GLMs via glum if available, else regularized sklearn fallback
    GLR = _try_import_glum()
    if GLR is not None:
        freq_en = GLR(family="poisson", l1_ratio=0.5, alpha=1e-3, max_iter=500).fit(
            X_train_proc, y_freq, sample_weight=w_freq
        )
        sev_en = GLR(family="gamma", l1_ratio=0.5, alpha=1e-3, max_iter=500).fit(
            X_sev_proc, y_sev, sample_weight=w_sev
        )
    else:
        freq_en = PoissonRegressor(alpha=1e-2, max_iter=500).fit(X_train_proc, y_freq, sample_weight=w_freq)
        sev_en = GammaRegressor(alpha=1e-2, max_iter=500).fit(X_sev_proc, y_sev, sample_weight=w_sev)

    # EBM (Explainable Boosting Machine) if available, else fallback
    EBM = _try_import_ebm()
    feature_cols = numeric_cols + categorical_cols
    if EBM is not None:
        freq_ebm = EBM(interactions=3, random_state=random_state).fit(
            train_df[feature_cols], y_freq, sample_weight=w_freq
        )
        sev_ebm = EBM(interactions=3, random_state=random_state).fit(
            sev_train_df[feature_cols], y_sev, sample_weight=w_sev
        )
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        freq_ebm = HistGradientBoostingRegressor(loss="poisson", random_state=random_state).fit(
            X_train_proc, y_freq, sample_weight=w_freq
        )
        sev_ebm = HistGradientBoostingRegressor(loss="squared_error", random_state=random_state).fit(
            X_sev_proc, y_sev, sample_weight=w_sev
        )

    return PricingModels(
        freq_glm=freq_glm,
        sev_glm=sev_glm,
        freq_elasticnet=freq_en,
        sev_elasticnet=sev_en,
        freq_ebm=freq_ebm,
        sev_ebm=sev_ebm,
        preprocessor=preprocessor,
    )


def predict_pure_premium(
    models: PricingModels,
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, np.ndarray]:
    feature_cols = numeric_cols + categorical_cols
    X_proc = models.preprocessor.transform(df[feature_cols])

    glm_freq = models.freq_glm.predict(X_proc)
    glm_sev = models.sev_glm.predict(X_proc)

    en_freq = models.freq_elasticnet.predict(X_proc)
    en_sev = models.sev_elasticnet.predict(X_proc)

    if hasattr(models.freq_ebm, "predict") and "interpret" in type(models.freq_ebm).__module__:
        ebm_freq = models.freq_ebm.predict(df[feature_cols])
        ebm_sev = models.sev_ebm.predict(df[feature_cols])
    else:
        ebm_freq = models.freq_ebm.predict(X_proc)
        ebm_sev = models.sev_ebm.predict(X_proc)

    return {
        "glm": glm_freq * glm_sev,
        "elasticnet": en_freq * en_sev,
        "ebm": ebm_freq * ebm_sev,
        "glm_freq": glm_freq,
        "elasticnet_freq": en_freq,
        "ebm_freq": ebm_freq,
    }