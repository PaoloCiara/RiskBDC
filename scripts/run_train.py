"""
scripts/run_train.py
────────────────────
Trains all three BDC models in sequence:
  1. NAV Prediction Model
  2. Dividend Cut Probability Model
  3. Discount-to-NAV Alpha Model

Usage:
  python scripts/run_train.py
  python scripts/run_train.py --model nav       # train one only
  python scripts/run_train.py --model dividend
  python scripts/run_train.py --model discount
"""

import argparse
import pandas as pd
from bdc_lab.config.settings import PROCESSED_DATA_DIR, MODELS_DIR
from bdc_lab.utils.io import load_csv, save_csv
from bdc_lab.models.nav_model       import train_nav_model,      predict_nav
from bdc_lab.models.dividend_model  import train_dividend_model, predict_dividend_risk
from bdc_lab.models.discount_model  import train_discount_model, predict_discount_alpha


def main(args):
    print("=" * 60)
    print("  BDC Credit Dislocation & Dividend Risk Engine")
    print("  Training Pipeline")
    print("=" * 60 + "\n")

    features_path = PROCESSED_DATA_DIR / "bdc_features.csv"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Features file not found: {features_path}\n"
            "Run `python scripts/build_features.py` first."
        )

    print(f"Loading features from {features_path}...")
    features = load_csv(features_path)
    features["date"] = pd.to_datetime(features["date"])
    print(f"  {len(features):,} rows  |  {features['ticker'].nunique()} tickers\n")

    run_all = args.model == "all"

    # ── Module 1: NAV ──────────────────────────────────────────────────────
    if run_all or args.model == "nav":
        print("\n" + "─" * 40)
        print("MODULE 1: NAV Prediction Model")
        print("─" * 40)
        nav_results = train_nav_model(features, MODELS_DIR)

        nav_preds = predict_nav(features, MODELS_DIR)
        save_csv(nav_preds, PROCESSED_DATA_DIR / "nav_predictions.csv")
        print("\nCurrent NAV Risk Scores:")
        print(nav_preds.to_string(index=False))

    # ── Module 2: Dividend ─────────────────────────────────────────────────
    if run_all or args.model == "dividend":
        print("\n" + "─" * 40)
        print("MODULE 2: Dividend Cut Probability Model")
        print("─" * 40)
        div_results = train_dividend_model(features, MODELS_DIR)

        div_preds = predict_dividend_risk(features, MODELS_DIR)
        save_csv(div_preds, PROCESSED_DATA_DIR / "dividend_predictions.csv")
        print("\nCurrent Dividend Risk Scores:")
        print(div_preds.to_string(index=False))

    # ── Module 3: Discount Alpha ───────────────────────────────────────────
    if run_all or args.model == "discount":
        print("\n" + "─" * 40)
        print("MODULE 3: Discount-to-NAV Alpha Model")
        print("─" * 40)
        disc_results = train_discount_model(features, MODELS_DIR)

        disc_preds = predict_discount_alpha(features, MODELS_DIR)
        save_csv(disc_preds, PROCESSED_DATA_DIR / "discount_signals.csv")
        print("\nCurrent Discount Alpha Signals:")
        print(disc_preds.to_string(index=False))

    print("\n" + "=" * 60)
    print("  Training complete.")
    print(f"  Models saved to: {MODELS_DIR}")
    print(f"  Predictions saved to: {PROCESSED_DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["all", "nav", "dividend", "discount"],
        default="all",
        help="Which model to train (default: all)",
    )
    main(parser.parse_args())