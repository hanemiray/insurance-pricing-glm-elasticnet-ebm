from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
FREQ_DATA_ID = 41214
SEV_DATA_ID = 41215


def load_raw_fremtpl2(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    freq_path = raw_dir / "freMTPL2freq.parquet"
    sev_path = raw_dir / "freMTPL2sev.parquet"

    if freq_path.exists() and sev_path.exists():
        return pd.read_parquet(freq_path), pd.read_parquet(sev_path)

    freq = fetch_openml(data_id=FREQ_DATA_ID, as_frame=True, parser="auto").frame
    sev = fetch_openml(data_id=SEV_DATA_ID, as_frame=True, parser="auto").frame

    freq.to_parquet(freq_path, index=False)
    sev.to_parquet(sev_path, index=False)
    return freq, sev


def reconcile_claims(freq: pd.DataFrame, sev: pd.DataFrame) -> dict[str, float]:
    """Count the claims that cannot be matched between the two raw tables."""
    has_amount = freq["IDpol"].astype(np.int64).isin(sev["IDpol"].astype(np.int64))
    in_freq = sev["IDpol"].astype(np.int64).isin(freq["IDpol"].astype(np.int64))
    total = float(freq["ClaimNb"].sum())
    dropped = float(freq.loc[~has_amount, "ClaimNb"].sum())
    return {
        "claims_total": total,
        "claims_without_amount": dropped,
        "share_without_amount": dropped / total if total > 0 else 0.0,
        "sev_rows_without_policy": int((~in_freq).sum()),
    }


def prepare_fremtpl2(
    freq: pd.DataFrame,
    sev: pd.DataFrame,
    max_claim_nb: int = 4,
    max_exposure: float = 1.0,
    max_claim_amount: float | None = 200_000.0,
) -> pd.DataFrame:
    df_freq = freq.copy()
    df_sev = sev.copy()

    df_freq["IDpol"] = df_freq["IDpol"].astype(np.int64)
    df_sev["IDpol"] = df_sev["IDpol"].astype(np.int64)

    sev_agg = (
        df_sev.groupby("IDpol", as_index=False)["ClaimAmount"]
        .sum()
        .rename(columns={"ClaimAmount": "ClaimAmount"})
    )

    df = df_freq.merge(sev_agg, on="IDpol", how="left")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0).astype(float)

    df = df[df["Exposure"] > 0].copy()
    df["Exposure"] = df["Exposure"].clip(upper=max_exposure).astype(float)
    df["ClaimNb"] = df["ClaimNb"].clip(lower=0, upper=max_claim_nb).astype(float)

    # Claims with no recorded amount are treated as zero-cost and leave the
    # frequency target too; reconcile_claims() reports how many there are.
    df.loc[df["ClaimAmount"] == 0, "ClaimNb"] = 0.0
    df.loc[df["ClaimNb"] == 0, "ClaimAmount"] = 0.0

    df["ClaimAmountUncapped"] = df["ClaimAmount"]
    if max_claim_amount is not None:
        df["ClaimAmount"] = df["ClaimAmount"].clip(upper=max_claim_amount)

    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]

    cat_cols = ["Area", "VehBrand", "VehGas", "Region"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df.reset_index(drop=True)


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stratify_flag = (df["ClaimNb"] > 0).astype(int)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_flag,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def large_loss_loading(df: pd.DataFrame) -> float:
    """Factor that restores the cost removed by the per-policy cap. Use training data only."""
    capped = float(df["ClaimAmount"].sum())
    return float(df["ClaimAmountUncapped"].sum()) / capped if capped > 0 else 1.0


def get_severity_subset(df: pd.DataFrame) -> pd.DataFrame:
    sev_df = df[(df["ClaimNb"] > 0) & (df["ClaimAmount"] > 0)].copy()
    sev_df["Severity"] = sev_df["ClaimAmount"] / sev_df["ClaimNb"]
    return sev_df.reset_index(drop=True)


if __name__ == "__main__":
    freq_raw, sev_raw = load_raw_fremtpl2()
    cleaned = prepare_fremtpl2(freq_raw, sev_raw)
    train_df, test_df = split_data(cleaned)
    sev_train = get_severity_subset(train_df)

    print(f"Raw freq shape:    {freq_raw.shape}")
    print(f"Raw sev shape:     {sev_raw.shape}")
    print(f"Cleaned shape:     {cleaned.shape}")
    print(f"Total Exposure:    {cleaned['Exposure'].sum():,.2f}")
    print(f"Total ClaimNb:     {cleaned['ClaimNb'].sum():,.0f}")
    print(f"Claim Rate:        {(cleaned['ClaimNb'].sum() / cleaned['Exposure'].sum()):.4f}")
    print(f"Train / Test:      {len(train_df):,} / {len(test_df):,}")
    print(f"Severity train:    {len(sev_train):,}")
