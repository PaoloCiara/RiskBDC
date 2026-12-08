"""
discount_model.py
─────────────────
Module 3 — Discount-to-NAV Alpha Model

BDCs trade at persistent premiums or discounts to NAV. The model ranks which
discounts are likely to narrow (long) or widen (avoid) over the next quarter.

Target  : forward_discount_change — change in discount_to_nav (price vs the
          latest *filed* SEC NAV) over the next 3 month-ends
Sample  : one row per ticker per month-end (non-daily, to limit overlap)
CV      : folds by month, gap 3 months (target horizon); judged on per-month
          cross-sectional IC, since the signal ranks BDCs against each other
Baselines: "no change" (MAE) and mean reversion, i.e. −z-score (ranking)
Signal  : cross-sectional tercile of the score → Long / Neutral / Avoid
Champion: if the model does not beat mean reversion out-of-sample, the
          published signal is the −z-score ranking (see `source` column)
Output  : models/discount_model.pkl, data/processed/discount_signals.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bdc_lab.models.evaluation import cross_validate, fit_final, print_report

DISCOUNT_FEATURES = [
    "discount_to_nav",
    "discount_zscore",
    "nav_change_1q",
    "nii_div_coverage",
    "rolling_vol_21d",
    "drawdown_252d",
    "price_to_ma20",
    "price_to_ma60",
    "trailing_div_yield",
    "div_growth_1q",
    "hy_spread",
    "ig_spread",
    "yield_curve_spread",
    "sofr",
]

TARGET_COL = "forward_discount_change"
KEY_COL = "month"
HORIZON_MONTHS = 3
BASELINE_SIGNAL = "mean reversion (-zscore)"


def engineer_discount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Discount z-score vs its own trailing 252-day mean/std (daily rows)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])
    g = df.groupby("ticker")["discount_to_nav"]
    mean = g.transform(lambda s: s.rolling(252, min_periods=63).mean())
    std = g.transform(lambda s: s.rolling(252, min_periods=63).std())
    df["discount_zscore"] = (df["discount_to_nav"] - mean) / (std + 1e-8)
    df["neg_zscore"] = -df["discount_zscore"]
    return df


def prepare_discount_dataset(features: pd.DataFrame) -> pd.DataFrame:
    df = engineer_discount_features(features)
    df[KEY_COL] = df["date"].dt.to_period("M")
    monthly = df.groupby(["ticker", KEY_COL], as_index=False).last()
    monthly = monthly.sort_values(["ticker", KEY_COL]).reset_index(drop=True)

    fwd = monthly.groupby("ticker")[[KEY_COL, "discount_to_nav"]].shift(-HORIZON_MONTHS)
    month_num = monthly[KEY_COL].apply(lambda p: p.ordinal)
    fwd_num = fwd[KEY_COL].apply(lambda p: p.ordinal if pd.notna(p) else np.nan)
    exact = (fwd_num - month_num) == HORIZON_MONTHS
    monthly[TARGET_COL] = (fwd["discount_to_nav"] - monthly["discount_to_nav"]).where(exact)

    monthly = monthly.dropna(subset=[TARGET_COL, "discount_to_nav"])
    return monthly.sort_values([KEY_COL, "ticker"]).reset_index(drop=True)


def train_discount_model(features: pd.DataFrame, models_dir: Path, n_splits: int = 5) -> dict:
    df = prepare_discount_dataset(features)
    print(f"Training Discount model: {df['ticker'].nunique()} tickers, "
          f"{len(DISCOUNT_FEATURES)} features, {HORIZON_MONTHS}-month horizon")

    res = cross_validate(
        df, DISCOUNT_FEATURES, TARGET_COL, KEY_COL, task="regression",
        baseline_scores={"no change": 0.0, "mean reversion (-zscore)": "neg_zscore"},
        n_splits=n_splits, gap=HORIZON_MONTHS,
        primary="ic", rank_only=frozenset({"mean reversion (-zscore)"}),
    )
    print_report(res, "per-month cross-sectional IC")

    model = fit_final(df, DISCOUNT_FEATURES, TARGET_COL, "regression", res.best)
    models_dir.mkdir(parents=True, exist_ok=True)
    # Champion: publish the mean-reversion ranking if the model has no edge
    champion = res.best if res.beats_baseline else BASELINE_SIGNAL
    print(f"  Published signals will come from: {champion}")
    joblib.dump({"model": model, "features": DISCOUNT_FEATURES, "name": res.best,
                 "champion": champion},
                models_dir / "discount_model.pkl")
    print(f"  Saved: {models_dir / 'discount_model.pkl'}")
    return res.summary()


def predict_discount_alpha(features: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """
    Score each BDC: predicted 3-month change in discount (positive = discount
    narrows / premium grows) and a cross-sectional tercile signal.
    """
    bundle = joblib.load(models_dir / "discount_model.pkl")
    df = engineer_discount_features(features)
    latest = df.groupby("ticker").tail(1).copy()

    champion = bundle.get("champion", bundle["name"])
    if champion == BASELINE_SIGNAL:
        score = latest["neg_zscore"].to_numpy(dtype=float)
        latest["predicted_discount_change"] = np.nan  # a ranking, not a forecast
    else:
        score = bundle["model"].predict(latest[bundle["features"]])
        latest["predicted_discount_change"] = score
    latest["signal_score"] = score
    latest["source"] = champion
    rank = pd.Series(score, index=latest.index).rank(pct=True)
    latest["alpha_signal"] = pd.cut(
        rank, bins=[0, 1 / 3, 2 / 3, 1.0], labels=["Avoid", "Neutral", "Long"],
        include_lowest=True,
    )

    cols = ["ticker", "date", "close", "nav_per_share", "discount_to_nav", "discount_zscore",
            "predicted_discount_change", "signal_score", "alpha_signal", "source"]
    return latest[cols].reset_index(drop=True)
