"""
nav_model.py
────────────
Module 1 — NAV Prediction Model

Target  : next-quarter NAV change (regression)
Proxy   : we use drawdown_252d change as NAV proxy until SEC fundamental
          data is wired in. Swap TARGET_COL once you have real NAV data.

Model   : XGBoost regressor with time-series cross-validation
Output  : trained model saved to models/nav_model.pkl
          predictions saved to data/processed/nav_predictions.csv
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# Features used for NAV prediction
NAV_FEATURES = [
    "rolling_vol_21d",
    "drawdown_252d",
    "price_to_ma20",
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

TARGET_COL = "nav_change_proxy"  # swap to real NAV column when available


def prepare_nav_dataset(features: pd.DataFrame) -> pd.DataFrame:
    """
    Create the NAV prediction dataset.
    Target = 1-quarter-forward change in drawdown_252d (NAV proxy).
    """
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    # Forward-shift target by ~63 trading days (1 quarter)
    df[TARGET_COL] = (
        df.groupby("ticker")["drawdown_252d"]
        .shift(-63)
        - df["drawdown_252d"]
    )

    # Drop rows missing features or target
    cols_needed = NAV_FEATURES + [TARGET_COL, "date", "ticker"]
    df = df[cols_needed].dropna()

    return df


def train_nav_model(
    features: pd.DataFrame,
    models_dir: Path,
    n_splits: int = 5,
) -> dict:
    """
    Train XGBoost NAV model with time-series cross-validation.
    Returns dict with model, scaler, metrics.
    """
    df = prepare_nav_dataset(features)

    X = df[NAV_FEATURES].values
    y = df[TARGET_COL].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    mae_scores, r2_scores = [], []

    print(f"Training NAV model on {len(df):,} samples, {len(NAV_FEATURES)} features")
    print(f"Time-series CV with {n_splits} splits...\n")

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        r2  = r2_score(y_val, preds)
        mae_scores.append(mae)
        r2_scores.append(r2)
        print(f"  Fold {fold+1}: MAE={mae:.4f}  R²={r2:.4f}")

    # Final model trained on all data
    final_model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    final_model.fit(X_scaled, y)

    print(f"\nCV Summary — MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
    print(f"CV Summary — R²:  {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")

    # Feature importance
    importance = pd.Series(
        final_model.feature_importances_,
        index=NAV_FEATURES,
    ).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importance.head(8).to_string())

    # Save
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, models_dir / "nav_model.pkl")
    joblib.dump(scaler,      models_dir / "nav_scaler.pkl")
    print(f"\nSaved: {models_dir / 'nav_model.pkl'}")

    return {
        "model": final_model,
        "scaler": scaler,
        "features": NAV_FEATURES,
        "cv_mae": np.mean(mae_scores),
        "cv_r2":  np.mean(r2_scores),
        "feature_importance": importance,
    }


def predict_nav(
    features: pd.DataFrame,
    models_dir: Path,
) -> pd.DataFrame:
    """
    Load saved model and score the current BDC universe.
    Returns a DataFrame with ticker, date, predicted_nav_change, risk_tier.
    """
    model  = joblib.load(models_dir / "nav_model.pkl")
    scaler = joblib.load(models_dir / "nav_scaler.pkl")

    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    # Use most recent row per ticker
    latest = df.groupby("ticker").tail(1).copy()
    available = [c for c in NAV_FEATURES if c in latest.columns]
    missing   = [c for c in NAV_FEATURES if c not in latest.columns]
    if missing:
        print(f"[WARN] Missing features for NAV prediction: {missing}")

    X = latest[available].fillna(0).values
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    latest["predicted_nav_change"] = preds
    latest["nav_risk_tier"] = pd.cut(
        preds,
        bins=[-np.inf, -0.05, -0.02, 0.02, np.inf],
        labels=["High Risk", "Elevated", "Neutral", "Positive"],
    )

    return latest[["ticker", "date", "predicted_nav_change", "nav_risk_tier"]].reset_index(drop=True)