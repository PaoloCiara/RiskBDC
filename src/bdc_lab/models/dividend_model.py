"""
dividend_model.py
─────────────────
Module 2 — Dividend Cut Probability Model

Target  : regular-dividend cut next quarter (`reg_div_cut` at q+1, from
          features.build_regular_dividends — supplementals/specials excluded)
Sample  : one row per ticker per quarter-end, features as of that day
CV      : folds by quarter, gap 2 quarters (the label looks at q+1 and q+2)
Baselines: low NII coverage of the regular dividend; last quarter's dividend drop
Output  : models/dividend_model.pkl, data/processed/dividend_predictions.csv

Cuts are rare (~4% of ticker-quarters), so treat probabilities as a ranking
with wide error bars, not precise odds.
"""

from pathlib import Path

import joblib
import pandas as pd

from bdc_lab.models.evaluation import cross_validate, fit_final, print_report

DIV_FEATURES = [
    "trailing_div_yield",
    "nii_div_coverage",
    "discount_to_nav",
    "nav_change_1q",
    "div_growth_1q",
    "div_growth_1y",
    "rolling_vol_21d",
    "drawdown_252d",
    "price_to_ma60",
    "sofr",
    "fed_funds",
    "yield_curve_spread",
    "hy_spread",
    "ig_spread",
]

TARGET_COL = "cut_next_quarter"
KEY_COL = "quarter"


def prepare_div_dataset(features: pd.DataFrame, div_quarterly: pd.DataFrame) -> pd.DataFrame:
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df[KEY_COL] = df["date"].dt.to_period("Q")
    q_rows = df.sort_values("date").groupby(["ticker", KEY_COL], as_index=False).last()

    # The label for quarter q+1 belongs on the row observed at the end of q
    labels = pd.DataFrame({
        "ticker": div_quarterly["ticker"],
        KEY_COL: pd.PeriodIndex(div_quarterly["quarter"], freq="Q") - 1,
        TARGET_COL: div_quarterly["reg_div_cut"],
    })
    q_rows = q_rows.merge(labels, on=["ticker", KEY_COL], how="inner")

    # Baseline scores (higher = riskier)
    q_rows["neg_coverage"] = -q_rows["nii_div_coverage"]
    q_rows["neg_div_growth_1q"] = -q_rows["div_growth_1q"]

    q_rows = q_rows.dropna(subset=[TARGET_COL])
    return q_rows.sort_values([KEY_COL, "ticker"]).reset_index(drop=True)


def train_dividend_model(
    features: pd.DataFrame,
    div_quarterly: pd.DataFrame,
    models_dir: Path,
    n_splits: int = 5,
) -> dict:
    df = prepare_div_dataset(features, div_quarterly)
    print(f"Training Dividend Cut model: {df['ticker'].nunique()} tickers, "
          f"{len(DIV_FEATURES)} features, cut rate {df[TARGET_COL].mean():.1%} "
          f"({int(df[TARGET_COL].sum())} cuts)")

    res = cross_validate(
        df, DIV_FEATURES, TARGET_COL, KEY_COL, task="classification",
        baseline_scores={"low NII coverage": "neg_coverage",
                         "last quarter's dividend drop": "neg_div_growth_1q"},
        n_splits=n_splits, gap=2,
    )
    print_report(res, "ROC-AUC")

    model = fit_final(df, DIV_FEATURES, TARGET_COL, "classification", res.best)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": DIV_FEATURES, "name": res.best},
                models_dir / "dividend_model.pkl")
    print(f"  Saved: {models_dir / 'dividend_model.pkl'}")
    return res.summary()


def predict_dividend_risk(features: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """Probability of a regular-dividend cut next quarter, per ticker."""
    bundle = joblib.load(models_dir / "dividend_model.pkl")
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = df.sort_values(["ticker", "date"]).groupby("ticker").tail(1).copy()

    probs = bundle["model"].predict_proba(latest[bundle["features"]])[:, 1]
    latest["cut_probability"] = probs
    # Base rate is ~4% per quarter; tiers are relative to that
    latest["div_risk_label"] = pd.cut(
        probs, bins=[0, 0.05, 0.10, 0.20, 1.0],
        labels=["Low", "Moderate", "Elevated", "High"], include_lowest=True,
    )
    return latest[["ticker", "date", "cut_probability", "div_risk_label",
                   "nii_div_coverage"]].reset_index(drop=True)
