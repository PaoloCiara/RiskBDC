"""
scripts/run_train.py
────────────────────
Trains all three BDC models in sequence:
  1. NAV Prediction Model
  2. Dividend Cut Probability Model
  3. Discount-to-NAV Alpha Model

Each model is cross-validated out-of-time against simple baselines; the
results are written to models/model_metrics.json (shown in the dashboard).

Usage:
  python scripts/run_train.py
  python scripts/run_train.py --model nav       # train one only
  python scripts/run_train.py --model dividend
  python scripts/run_train.py --model discount
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bdc_lab.config.settings import MODELS_DIR, PROCESSED_DATA_DIR
from bdc_lab.models.discount_model import predict_discount_alpha, train_discount_model
from bdc_lab.models.dividend_model import predict_dividend_risk, train_dividend_model
from bdc_lab.models.nav_model import predict_nav, train_nav_model
from bdc_lab.utils.io import load_csv, save_csv

METRICS_PATH = MODELS_DIR / "model_metrics.json"


def _section(title: str) -> None:
    print("\n" + "─" * 60 + f"\n{title}\n" + "─" * 60)


def _clean(obj):
    """Make metrics JSON-serialisable (NaN → None)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main(args):
    print("=" * 60)
    print("  BDC Credit Dislocation & Dividend Risk Engine — Training")
    print("=" * 60)

    features_path = PROCESSED_DATA_DIR / "bdc_features.csv"
    div_q_path = PROCESSED_DATA_DIR / "dividend_quarterly.csv"
    for p in (features_path, div_q_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found — run `python scripts/build_features.py` first.")

    features = load_csv(features_path)
    features["date"] = pd.to_datetime(features["date"])
    print(f"Features: {len(features):,} rows | {features['ticker'].nunique()} tickers")

    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    run_all = args.model == "all"

    if run_all or args.model == "nav":
        _section("MODULE 1: NAV Prediction Model")
        metrics["nav"] = train_nav_model(features, MODELS_DIR)
        preds = predict_nav(features, MODELS_DIR)
        save_csv(preds, PROCESSED_DATA_DIR / "nav_predictions.csv")
        print("\nCurrent NAV forecasts:\n" + preds.to_string(index=False))

    if run_all or args.model == "dividend":
        _section("MODULE 2: Dividend Cut Probability Model")
        div_q = load_csv(div_q_path)
        metrics["dividend"] = train_dividend_model(features, div_q, MODELS_DIR)
        preds = predict_dividend_risk(features, MODELS_DIR)
        save_csv(preds, PROCESSED_DATA_DIR / "dividend_predictions.csv")
        print("\nCurrent dividend cut risk:\n" + preds.to_string(index=False))

    if run_all or args.model == "discount":
        _section("MODULE 3: Discount-to-NAV Alpha Model")
        metrics["discount"] = train_discount_model(features, MODELS_DIR)
        preds = predict_discount_alpha(features, MODELS_DIR)
        save_csv(preds, PROCESSED_DATA_DIR / "discount_signals.csv")
        print("\nCurrent discount signals:\n" + preds.to_string(index=False))

    metrics["trained_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    METRICS_PATH.write_text(json.dumps(_clean(metrics), indent=2))

    print("\n" + "=" * 60)
    for name in ("nav", "dividend", "discount"):
        if name in metrics:
            m = metrics[name]
            flag = "beats baseline" if m["beats_baseline"] else "NO edge over baseline"
            print(f"  {name:9s} → {m['best_model']:6s} | {flag}")
    print(f"  Metrics: {METRICS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "nav", "dividend", "discount"], default="all")
    main(parser.parse_args())
