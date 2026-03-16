"""
scripts/ingest_rates.py
Downloads macro rate series from FRED and saves to data/raw/macro_rates.csv.

Requires a free FRED API key in your .env file:
    FRED_API_KEY=your_key_here

Get one at: https://fred.stlouisfed.org/docs/api/api_key.html

Usage (from project root, venv active):
    python scripts/ingest_rates.py
    python scripts/ingest_rates.py --start 2015-01-01
"""

import argparse
import os
import sys

import pandas as pd
from dotenv import load_dotenv

from bdc_lab.config.settings import PRICE_START_DATE, RATE_SERIES, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv


# ── Core download ──────────────────────────────────────────────────────────────

def download_fred_series(
    api_key: str,
    series_map: dict[str, str],
    start: str = PRICE_START_DATE,
) -> pd.DataFrame:
    """
    Download each FRED series and return a tidy long-format DataFrame.

    Columns: date, value, series_name, series_id
    """
    try:
        from fredapi import Fred
    except ImportError:
        print("  [ERROR] fredapi not installed. Run: pip install fredapi")
        sys.exit(1)

    fred = Fred(api_key=api_key)
    frames: list[pd.DataFrame] = []

    for name, series_id in series_map.items():
        try:
            series = fred.get_series(series_id, observation_start=start)
        except Exception as exc:
            print(f"  [WARN] {name} ({series_id}): fetch error — {exc}")
            continue

        if series.empty:
            print(f"  [WARN] {name} ({series_id}): no data returned")
            continue

        df = series.reset_index()
        df.columns = ["date", "value"]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df["series_name"] = name
        df["series_id"]   = series_id

        # Drop rows where FRED has NaN (weekends / holidays for daily series)
        df = df.dropna(subset=["value"])

        frames.append(df)
        print(f"  {name:20s} ({series_id}): {len(df):,} observations")

    if not frames:
        raise ValueError("No FRED data downloaded for any series.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["series_name", "date"]).reset_index(drop=True)
    return combined


# ── Wide pivot helper ──────────────────────────────────────────────────────────

def pivot_rates_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the long-format rates table to wide format (one column per series).
    Useful for joining to the price feature table.

        date | sofr | fed_funds | 10y_treasury | 2y_treasury | hy_spread | ig_spread
    """
    wide = (
        long_df.pivot_table(index="date", columns="series_name", values="value", aggfunc="last")
        .reset_index()
    )
    wide.columns.name = None
    return wide


# ── Entry point ────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download FRED macro rate series.")
    parser.add_argument(
        "--start",
        default=PRICE_START_DATE,
        help=f"Start date (default: {PRICE_START_DATE})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    load_dotenv()

    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        print("\n[ERROR] FRED_API_KEY not found.")
        print("  1. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html")
        print("  2. Add it to your .env file:  FRED_API_KEY=your_key_here\n")
        sys.exit(1)

    args = _parse_args()

    print(f"\n{'─'*55}")
    print(f"  FRED Rate Ingestion  |  {len(RATE_SERIES)} series  |  start={args.start}")
    print(f"{'─'*55}")

    print("\nDownloading FRED series...")
    rates_long = download_fred_series(api_key, RATE_SERIES, start=args.start)
    rates_wide = pivot_rates_wide(rates_long)

    long_path = RAW_DATA_DIR / "macro_rates.csv"
    wide_path = RAW_DATA_DIR / "macro_rates_wide.csv"

    save_csv(rates_long, long_path)
    save_csv(rates_wide, wide_path)

    print(f"\n{'─'*55}")
    print(f"  Saved {len(rates_long):,} rows (long)  → {long_path.name}")
    print(f"  Saved {len(rates_wide):,} rows (wide)  → {wide_path.name}")
    print(f"{'─'*55}\n")