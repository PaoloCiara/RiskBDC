"""
discount_model.py
─────────────────
Module 3 — Discount-to-NAV Alpha Model

This is the most interesting model. BDCs trade at persistent premiums or
discounts to NAV. We model when a discount is likely to revert (long signal)
or a premium is likely to compress (short/avoid signal).

Target  : forward_discount_change — how much discount_to_nav (price vs the
          latest *filed* SEC NAV) changes over the next 63 trading days

Signal  : z-score of current discount vs 1-year rolling mean.
          Extreme discounts in high-quality BDCs → long opportunity.

Model   : XGBoost regressor
Output  : models/discount_model.pkl
          data/processed/discount_signals.csv
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

DISCOUNT_FEATURES = [
    "discount_to_nav",
    "discount_zscore",           # engineered below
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


def engineer_discount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add discount z-score relative to 252-day rolling mean/std."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    rolling_mean = (
        df.groupby("ticker")["discount_to_nav"]
        .transform(lambda s: s.rolling(252, min_periods=63).mean())
    )
    rolling_std = (
        df.groupby("ticker")["discount_to_nav"]
        .transform(lambda s: s.rolling(252, min_periods=63).std())
    )
    df["discount_zscore"] = (df["discount_to_nav"] - rolling_mean) / (rolling_std + 1e-8)

    return df


def prepare_discount_dataset(features: pd.DataFrame) -> pd.DataFrame:
    df = engineer_discount_features(features)
    df = df.sort_values(["ticker", "date"])

    # Target: forward 63-day change in discount
    df[TARGET_COL] = (
        df.groupby("ticker")["discount_to_nav"]
        .shift(-63)
        - df["discount_to_nav"]
    )

    cols_needed = DISCOUNT_FEATURES + [TARGET_COL, "date", "ticker"]
    df = df[[c for c in cols_needed if c in df.columns]]
    # Only the target and the discount itself are required; XGBoost handles
    # gaps in the other features (e.g. credit spreads only exist from 2023).
    df = df.dropna(subset=[TARGET_COL, "discount_to_nav"])
    # Time order so CV folds are out-of-time
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def train_discount_model(
    features: pd.DataFrame,
    models_dir: Path,
    n_splits: int = 5,
) -> dict:
    df = prepare_discount_dataset(features)

    available_feats = [c for c in DISCOUNT_FEATURES if c in df.columns]
    X = df[available_feats].values
    y = df[TARGET_COL].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Training Discount-to-NAV model on {len(df):,} samples")
    print(f"  Features: {len(available_feats)}  |  CV splits: {n_splits}\n")

    # Targets overlap for 63 trading days; leave that gap between train and
    # validation (gap is in rows, ~one row per ticker per day).
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=63 * df["ticker"].nunique())
    mae_scores, r2_scores, base_mae = [], [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        r2  = r2_score(y_val, preds)
        mae_scores.append(mae)
        r2_scores.append(r2)
        base_mae.append(mean_absolute_error(y_val, np.zeros_like(y_val)))
        print(f"  Fold {fold+1}: MAE={mae:.4f}  R²={r2:.4f}  (baseline MAE={base_mae[-1]:.4f})")

    final_model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    final_model.fit(X_scaled, y)

    print(f"\nCV Summary — MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}"
          f"  vs baseline (no change) {np.mean(base_mae):.4f}")
    print(f"CV Summary — R²:  {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")

    importance = pd.Series(
        final_model.feature_importances_,
        index=available_feats,
    ).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importance.head(8).to_string())

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model,    models_dir / "discount_model.pkl")
    joblib.dump(scaler,         models_dir / "discount_scaler.pkl")
    joblib.dump(available_feats, models_dir / "discount_features.pkl")
    print(f"\nSaved: {models_dir / 'discount_model.pkl'}")

    return {
        "model": final_model,
        "scaler": scaler,
        "features": available_feats,
        "cv_mae": np.mean(mae_scores),
        "cv_r2":  np.mean(r2_scores),
        "feature_importance": importance,
    }


def predict_discount_alpha(
    features: pd.DataFrame,
    models_dir: Path,
) -> pd.DataFrame:
    """
    Score each BDC for discount reversion opportunity.
    Returns: ticker, nav_per_share, discount_to_nav, discount_zscore,
             predicted_discount_change, alpha_signal
    """
    model  = joblib.load(models_dir / "discount_model.pkl")
    scaler = joblib.load(models_dir / "discount_scaler.pkl")
    feats  = joblib.load(models_dir / "discount_features.pkl")

    df = engineer_discount_features(features)
    latest = df.groupby("ticker").tail(1).copy()

    X = latest[feats].values
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    latest["predicted_discount_change"] = preds
    # Alpha signal: large negative z-score + predicted reversion = BUY signal
    latest["alpha_signal"] = pd.cut(
        preds,
        bins=[-np.inf, -0.03, -0.01, 0.01, np.inf],
        labels=["Avoid", "Neutral", "Watch", "Long"],
    )

    cols = ["ticker", "date", "close", "nav_per_share", "discount_to_nav", "discount_zscore",
            "predicted_discount_change", "alpha_signal"]
    return latest[[c for c in cols if c in latest.columns]].reset_index(drop=True)