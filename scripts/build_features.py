"""
scripts/build_features.py
─────────────────────────
Runner: loads raw CSVs → builds all features → saves to processed/.
"""

import argparse
import pandas as pd
from bdc_lab.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR
from bdc_lab.features.build_features import build_all_features, build_regular_dividends
from bdc_lab.utils.io import load_csv, save_csv


def main(args):
    print("Loading raw data...")
    prices    = load_csv(RAW_DATA_DIR / "bdc_prices.csv")
    dividends = load_csv(RAW_DATA_DIR / "bdc_dividends.csv")
    rates     = load_csv(RAW_DATA_DIR / "macro_rates.csv")
    sec_path  = RAW_DATA_DIR / "bdc_sec_fundamentals.csv"
    sec       = load_csv(sec_path) if sec_path.exists() else None
    if sec is None:
        print("  [WARN] No SEC fundamentals — run scripts/ingest_sec.py for real NAV")

    print(f"  prices:    {len(prices):,} rows")
    print(f"  dividends: {len(dividends):,} rows")
    print(f"  rates:     {len(rates):,} rows")
    if sec is not None:
        print(f"  sec:       {len(sec):,} rows")

    print("\nBuilding features...")
    features = build_all_features(prices, dividends, rates, sec)

    out_path = PROCESSED_DATA_DIR / "bdc_features.csv"
    save_csv(features, out_path)

    print(f"\nSaved: {out_path}")
    print(f"  Shape : {features.shape}")
    print(f"  Tickers: {sorted(features['ticker'].unique().tolist())}")
    print(f"  Date range: {features['date'].min()} → {features['date'].max()}")
    print(f"\nColumns:\n  {list(features.columns)}")

    # Quarterly regular-dividend table with the cut label (uses future data,
    # so it is kept out of the feature file and only used as a target)
    div_q = build_regular_dividends(dividends)
    div_path = PROCESSED_DATA_DIR / "dividend_quarterly.csv"
    save_csv(div_q, div_path)
    n_cuts = int(div_q["reg_div_cut"].sum())
    print(f"\nSaved: {div_path}  ({n_cuts} regular-dividend cuts in "
          f"{div_q['reg_div_cut'].notna().sum()} labelled quarters)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-01-01")
    main(parser.parse_args())