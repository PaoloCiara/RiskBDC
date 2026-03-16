"""
scripts/build_features.py
Runs the full feature engineering pipeline:
  1. Load raw prices + dividends (required)
  2. Load wide macro rates if available (optional — skipped if file missing)
  3. Build all features
  4. Save to data/processed/bdc_features.csv

Usage (from project root, venv active):
    python scripts/build_features.py

Run ingest_prices.py first.  Run ingest_rates.py for macro features.
"""

from pathlib import Path

from bdc_lab.config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR
from bdc_lab.features.build_features import build_all_features
from bdc_lab.utils.io import load_csv, save_csv


if __name__ == "__main__":
    print("\n" + "─" * 55)
    print("  BDC Feature Engineering")
    print("─" * 55)

    # ── Required inputs ──────────────────────────────────────────────────────
    price_path    = RAW_DATA_DIR / "bdc_prices.csv"
    dividend_path = RAW_DATA_DIR / "bdc_dividends.csv"

    for path in (price_path, dividend_path):
        if not path.exists():
            print(f"\n[ERROR] Required file not found: {path}")
            print("  Run:  python scripts/ingest_prices.py  first.\n")
            raise SystemExit(1)

    print("\n[1/3] Loading raw data...")
    prices    = load_csv(price_path)
    dividends = load_csv(dividend_path)
    print(f"  Prices:    {len(prices):,} rows across {prices['ticker'].nunique()} tickers")
    print(f"  Dividends: {len(dividends):,} dividend records")

    # ── Optional macro input ─────────────────────────────────────────────────
    macro_wide_path = RAW_DATA_DIR / "macro_rates_wide.csv"
    macro_wide = None

    if macro_wide_path.exists():
        print("\n[2/3] Loading macro rates (wide)...")
        macro_wide = load_csv(macro_wide_path)
        print(f"  Macro:     {len(macro_wide):,} rows  |  columns: {list(macro_wide.columns)}")
    else:
        print("\n[2/3] Macro rates file not found — skipping macro features.")
        print(f"  (Run python scripts/ingest_rates.py to enable macro features)")

    # ── Build features ───────────────────────────────────────────────────────
    print("\n[3/3] Building features...")
    features = build_all_features(prices, dividends, macro_wide)

    output_path = PROCESSED_DATA_DIR / "bdc_features.csv"
    save_csv(features, output_path)

    print(f"\n{'─'*55}")
    print(f"  Output: {output_path.relative_to(output_path.parents[3])}")
    print(f"  Shape:  {features.shape[0]:,} rows × {features.shape[1]} columns")
    print(f"  Columns: {list(features.columns)}")
    print(f"{'─'*55}\n")