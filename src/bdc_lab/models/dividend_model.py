"""
dividend_model.py
─────────────────
Module 2 — Dividend Cut Probability Model

Target  : div_cut_flag (binary: 1 = dividend cut next quarter)
Model   : XGBoost classifier with time-series CV + SHAP interpretation
Output  : models/dividend_model.pkl
          data/processed/dividend_predictions.csv
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

DIV_FEATURES = [
    "trailing_div_yield",
    "nii_div_coverage",
    "discount_to_nav",
    "nav_change_1q",
    "div_growth_1q",
    "div_growth_1y",
    "rolling_vol_21d",
    "drawdown_252d",
    "price_to_ma20",
    "price_to_ma60",
    "sofr",
    "fed_funds",
    "yield_curve_spread",
    "hy_spread",
    "ig_spread",
]

TARGET_COL = "div_cut_flag"


def prepare_div_dataset(features: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare classification dataset.
    Forward-shift target so we are predicting NEXT quarter's cut.
    """
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"])

    # Forward shift cut flag by ~63 days (1 quarter ahead)
    df["future_div_cut"] = df.groupby("ticker")[TARGET_COL].shift(-63)

    cols_needed = DIV_FEATURES + ["future_div_cut", "date", "ticker"]
    # Only the target is required; XGBoost handles gaps in features
    df = df[cols_needed].dropna(subset=["future_div_cut"])
    # Time order so CV folds are out-of-time
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def train_dividend_model(
    features: pd.DataFrame,
    models_dir: Path,
    n_splits: int = 5,
) -> dict:
    """
    Train XGBoost classifier for dividend cut prediction.
    Handles class imbalance with sample weights.
    """
    df = prepare_div_dataset(features)

    X = df[DIV_FEATURES].values
    y = df["future_div_cut"].values.astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cut_rate = y.mean()
    print(f"Training Dividend Cut model on {len(df):,} samples")
    print(f"  Cut rate: {cut_rate:.1%}  |  Features: {len(DIV_FEATURES)}")
    print(f"  Time-series CV with {n_splits} splits...\n")

    # Targets look 63 trading days ahead; keep that gap between folds
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=63 * df["ticker"].nunique())
    auc_scores, ap_scores = [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_scaled)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        weights = compute_sample_weight("balanced", y_train)

        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=(1 - cut_rate) / cut_rate,
            random_state=42,
            verbosity=0,
            eval_metric="aucpr",
        )
        model.fit(
            X_train, y_train,
            sample_weight=weights,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        probs = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, probs) if y_val.sum() > 0 else 0
        ap  = average_precision_score(y_val, probs) if y_val.sum() > 0 else 0
        auc_scores.append(auc)
        ap_scores.append(ap)
        print(f"  Fold {fold+1}: ROC-AUC={auc:.4f}  Avg-Precision={ap:.4f}")

    # Final model on all data
    final_weights = compute_sample_weight("balanced", y)
    final_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(1 - cut_rate) / cut_rate,
        random_state=42,
        verbosity=0,
    )
    final_model.fit(X_scaled, y, sample_weight=final_weights)

    print(f"\nCV Summary — ROC-AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
    print(f"CV Summary — Avg-Precision: {np.mean(ap_scores):.4f} ± {np.std(ap_scores):.4f}")

    importance = pd.Series(
        final_model.feature_importances_,
        index=DIV_FEATURES,
    ).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(importance.head(8).to_string())

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, models_dir / "dividend_model.pkl")
    joblib.dump(scaler,      models_dir / "dividend_scaler.pkl")
    print(f"\nSaved: {models_dir / 'dividend_model.pkl'}")

    return {
        "model": final_model,
        "scaler": scaler,
        "features": DIV_FEATURES,
        "cv_auc": np.mean(auc_scores),
        "cv_ap":  np.mean(ap_scores),
        "feature_importance": importance,
    }


def predict_dividend_risk(
    features: pd.DataFrame,
    models_dir: Path,
) -> pd.DataFrame:
    """
    Score each BDC with its current dividend cut probability.
    Returns ticker, date, cut_probability, risk_label.
    """
    model  = joblib.load(models_dir / "dividend_model.pkl")
    scaler = joblib.load(models_dir / "dividend_scaler.pkl")

    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = df.groupby("ticker").tail(1).copy()

    available = [c for c in DIV_FEATURES if c in latest.columns]
    X = latest[available].values
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]

    latest["cut_probability"] = probs
    latest["div_risk_label"] = pd.cut(
        probs,
        bins=[0, 0.15, 0.35, 0.60, 1.0],
        labels=["Low", "Moderate", "Elevated", "High"],
    )

    return latest[["ticker", "date", "cut_probability", "div_risk_label"]].reset_index(drop=True)