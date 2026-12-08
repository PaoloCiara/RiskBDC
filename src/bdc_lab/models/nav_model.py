"""
nav_model.py
────────────
Module 1 — NAV Prediction Model

Target  : next reported quarterly change in NAV per share (SEC EDGAR),
          NAV(q+1) / NAV(q) - 1
Sample  : one row per ticker per NAV release, with features as of the first
          trading day that quarter's NAV was public (no look-ahead)
CV      : folds by NAV quarter, gap 1 quarter
Baselines: "no change" (MAE) and "last quarter's change repeats" (ranking)
Champion: if the model does not beat the best baseline out-of-sample, the
          published forecast is "last change repeats" (see `source` column)
Output  : models/nav_model.pkl, data/processed/nav_predictions.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bdc_lab.models.evaluation import cross_validate, fit_final, print_report

NAV_FEATURES = [
    "nav_change_1q",
    "discount_to_nav",
    "nii_div_coverage",
    "rolling_vol_21d",
    "drawdown_252d",
    "price_to_ma60",
    "trailing_div_yield",
    "div_growth_1q",
    "div_growth_1y",
    "sofr",
    "fed_funds",
    "10y_treasury",
    "yield_curve_spread",
    "hy_spread",
    "ig_spread",
]

TARGET_COL = "next_nav_change"
BASELINE_FORECAST = "last change repeats"
KEY_COL = "nav_quarter"


def prepare_nav_dataset(features: pd.DataFrame) -> pd.DataFrame:
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["nav_date"] = pd.to_datetime(df["nav_date"])
    df = df.dropna(subset=["nav_date"]).sort_values(["ticker", "date"])

    releases = df.groupby(["ticker", "nav_date"], as_index=False).first()
    releases = releases.sort_values(["ticker", "nav_date"])

    nxt = releases.groupby("ticker")[["nav_date", "nav_per_share"]].shift(-1)
    consecutive = (nxt["nav_date"] - releases["nav_date"]).dt.days.between(80, 100)
    releases[TARGET_COL] = (nxt["nav_per_share"] / releases["nav_per_share"] - 1).where(consecutive)
    releases[KEY_COL] = releases["nav_date"].dt.to_period("Q")

    return releases.dropna(subset=[TARGET_COL]).sort_values([KEY_COL, "ticker"]).reset_index(drop=True)


def train_nav_model(features: pd.DataFrame, models_dir: Path, n_splits: int = 5) -> dict:
    df = prepare_nav_dataset(features)
    print(f"Training NAV model: {df['ticker'].nunique()} tickers, {len(NAV_FEATURES)} features")

    res = cross_validate(
        df, NAV_FEATURES, TARGET_COL, KEY_COL, task="regression",
        baseline_scores={"no change": 0.0, "last change repeats": "nav_change_1q"},
        n_splits=n_splits, gap=1,
    )
    print_report(res, "Spearman rank correlation")

    model = fit_final(df, NAV_FEATURES, TARGET_COL, "regression", res.best)
    models_dir.mkdir(parents=True, exist_ok=True)
    # Champion: publish the baseline instead if the model has no edge over it
    champion = res.best if res.beats_baseline else BASELINE_FORECAST
    print(f"  Published forecasts will come from: {champion}")
    joblib.dump({"model": model, "features": NAV_FEATURES, "name": res.best,
                 "champion": champion},
                models_dir / "nav_model.pkl")
    print(f"  Saved: {models_dir / 'nav_model.pkl'}")
    return res.summary()


def predict_nav(features: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """Predicted change from the last reported NAV to the next one."""
    bundle = joblib.load(models_dir / "nav_model.pkl")
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = df.sort_values(["ticker", "date"]).groupby("ticker").tail(1).copy()

    champion = bundle.get("champion", bundle["name"])
    if champion == BASELINE_FORECAST:
        preds = latest["nav_change_1q"].to_numpy(dtype=float)
    else:
        preds = bundle["model"].predict(latest[bundle["features"]])
    latest["predicted_nav_change"] = preds
    latest["source"] = champion
    latest["nav_risk_tier"] = pd.cut(
        preds,
        bins=[-np.inf, -0.03, -0.01, 0.01, np.inf],
        labels=["High Risk", "Elevated", "Neutral", "Positive"],
    )
    cols = ["ticker", "date", "nav_per_share", "nav_date",
            "predicted_nav_change", "nav_risk_tier", "source"]
    return latest[cols].reset_index(drop=True)
