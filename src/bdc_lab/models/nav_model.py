"""
nav_model.py
────────────
Module 1 — NAV Prediction Model

Target  : next reported quarterly change in NAV per share (SEC EDGAR),
          i.e. NAV(q+1) / NAV(q) - 1
Sample  : one row per ticker per NAV release, taken on the first trading day
          the quarter's NAV was public (point-in-time, no look-ahead)

Model   : XGBoost regressor, time-ordered CV, compared to a "no change" baseline
Output  : models/nav_model.pkl
          data/processed/nav_predictions.csv
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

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

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
)


def prepare_nav_dataset(features: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (ticker, NAV quarter): features as of the first trading day
    the NAV was public; target = the following quarter's reported NAV change.
    """
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["nav_date"] = pd.to_datetime(df["nav_date"])
    df = df.dropna(subset=["nav_date"]).sort_values(["ticker", "date"])

    releases = df.groupby(["ticker", "nav_date"], as_index=False).first()
    releases = releases.sort_values(["ticker", "nav_date"])

    nxt = releases.groupby("ticker")[["nav_date", "nav_per_share"]].shift(-1)
    consecutive = (nxt["nav_date"] - releases["nav_date"]).dt.days.between(80, 100)
    releases[TARGET_COL] = (nxt["nav_per_share"] / releases["nav_per_share"] - 1).where(consecutive)

    releases = releases.dropna(subset=[TARGET_COL])
    # Time order (not ticker order) so CV folds are genuinely out-of-time
    return releases.sort_values(["date", "ticker"]).reset_index(drop=True)


def train_nav_model(
    features: pd.DataFrame,
    models_dir: Path,
    n_splits: int = 5,
) -> dict:
    df = prepare_nav_dataset(features)

    X = df[NAV_FEATURES].values
    y = df[TARGET_COL].values

    scaler = StandardScaler()  # NaNs pass through; XGBoost handles them
    X_scaled = scaler.fit_transform(X)

    print(f"Training NAV model on {len(df):,} quarterly releases, "
          f"{df['ticker'].nunique()} tickers, {len(NAV_FEATURES)} features")
    print(f"  Span: {df['nav_date'].min().date()} → {df['nav_date'].max().date()}")
    print(f"Time-series CV with {n_splits} splits (baseline = predict no change)...\n")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    mae_scores, r2_scores, base_mae = [], [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_scaled[train_idx], y[train_idx])

        preds = model.predict(X_scaled[val_idx])
        y_val = y[val_idx]
        mae_scores.append(mean_absolute_error(y_val, preds))
        r2_scores.append(r2_score(y_val, preds))
        base_mae.append(mean_absolute_error(y_val, np.zeros_like(y_val)))
        print(f"  Fold {fold+1}: MAE={mae_scores[-1]:.4f}  R²={r2_scores[-1]:.4f}  "
              f"(baseline MAE={base_mae[-1]:.4f})")

    final_model = xgb.XGBRegressor(**XGB_PARAMS)
    final_model.fit(X_scaled, y)

    print(f"\nCV Summary — MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}"
          f"  vs baseline {np.mean(base_mae):.4f}")
    print(f"CV Summary — R²:  {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")

    importance = pd.Series(
        final_model.feature_importances_, index=NAV_FEATURES
    ).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importance.head(8).to_string())

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, models_dir / "nav_model.pkl")
    joblib.dump(scaler,      models_dir / "nav_scaler.pkl")
    print(f"\nSaved: {models_dir / 'nav_model.pkl'}")

    return {
        "model": final_model,
        "scaler": scaler,
        "features": NAV_FEATURES,
        "cv_mae": np.mean(mae_scores),
        "cv_r2": np.mean(r2_scores),
        "baseline_mae": np.mean(base_mae),
        "feature_importance": importance,
    }


def predict_nav(
    features: pd.DataFrame,
    models_dir: Path,
) -> pd.DataFrame:
    """
    Score the latest row per ticker: predicted change from the last reported
    NAV to the next one.
    """
    model  = joblib.load(models_dir / "nav_model.pkl")
    scaler = joblib.load(models_dir / "nav_scaler.pkl")

    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = df.sort_values(["ticker", "date"]).groupby("ticker").tail(1).copy()

    X_scaled = scaler.transform(latest[NAV_FEATURES].values)
    preds = model.predict(X_scaled)

    latest["predicted_nav_change"] = preds
    latest["nav_risk_tier"] = pd.cut(
        preds,
        bins=[-np.inf, -0.03, -0.01, 0.01, np.inf],
        labels=["High Risk", "Elevated", "Neutral", "Positive"],
    )
    cols = ["ticker", "date", "nav_per_share", "nav_date",
            "predicted_nav_change", "nav_risk_tier"]
    return latest[cols].reset_index(drop=True)
