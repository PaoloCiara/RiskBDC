"""
scripts/ingest_prices.py
Downloads daily OHLCV prices and dividend history for every BDC ticker
defined in settings.BDC_TICKERS and writes them to data/raw/.

Usage (from project root, venv active):
    python scripts/ingest_prices.py
    python scripts/ingest_prices.py --start 2015-01-01
"""

import argparse
import sys
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from bdc_lab.config.settings import BDC_TICKERS, PRICE_START_DATE, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv


# ── Prices ─────────────────────────────────────────────────────────────────────

def download_prices(tickers: list[str], start: str = PRICE_START_DATE) -> pd.DataFrame:
    """
    Download daily OHLCV + adjusted close for each ticker.

    Returns a tidy long-format DataFrame with columns:
        date, open, high, low, close, adj_close, volume, ticker
    """
    frames: list[pd.DataFrame] = []

    for ticker in tickers:
        try:
            df = yf.download(
                ticker,
                start=start,
                auto_adjust=False,
                progress=False,
                actions=False,   # dividends handled separately
            )
        except Exception as exc:
            print(f"  [WARN] {ticker}: download error — {exc}")
            continue

        if df.empty:
            print(f"  [WARN] {ticker}: no data returned (may be delisted)")
            continue

        df = df.reset_index()

        # yfinance sometimes returns a MultiIndex when downloading a single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

        # Normalise column names
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        # Strip timezone info from Date so all rows are naive UTC dates
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()

        df["ticker"] = ticker

        # Keep only the columns we care about
        keep = [c for c in ["date", "open", "high", "low", "close", "adj_close", "volume", "ticker"]
                if c in df.columns]
        frames.append(df[keep])

        print(f"  {ticker}: {len(df):,} rows  ({df['date'].min().date()} → {df['date'].max().date()})")

    if not frames:
        raise ValueError("No price data downloaded for any ticker.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
    return combined


# ── Dividends ──────────────────────────────────────────────────────────────────

def download_dividends(tickers: list[str]) -> pd.DataFrame:
    """
    Download full dividend history for each ticker.

    Returns a long-format DataFrame with columns:
        date, dividend, ticker
    """
    rows: list[pd.DataFrame] = []

    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            divs = stock.dividends
        except Exception as exc:
            print(f"  [WARN] {ticker}: dividend fetch error — {exc}")
            continue

        if divs.empty:
            print(f"  [WARN] {ticker}: no dividend history")
            continue

        div_df = divs.reset_index()
        div_df.columns = ["date", "dividend"]

        # Strip timezone so dates are consistent with price dates
        div_df["date"] = pd.to_datetime(div_df["date"]).dt.tz_localize(None).dt.normalize()
        div_df["ticker"] = ticker
        rows.append(div_df)

        print(f"  {ticker}: {len(div_df)} dividend records")

    if not rows:
        print("  [WARN] No dividend data retrieved for any ticker.")
        return pd.DataFrame(columns=["date", "dividend", "ticker"])

    return pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


# ── Entry point ────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download BDC price and dividend data.")
    parser.add_argument(
        "--start",
        default=PRICE_START_DATE,
        help=f"Start date for price download (default: {PRICE_START_DATE})",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Override ticker list (space-separated). Defaults to settings.BDC_TICKERS.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tickers = args.tickers or BDC_TICKERS

    print(f"\n{'─'*55}")
    print(f"  BDC Price Ingestion  |  {len(tickers)} tickers  |  start={args.start}")
    print(f"{'─'*55}")

    print("\n[1/2] Downloading prices...")
    prices = download_prices(tickers, start=args.start)

    print("\n[2/2] Downloading dividends...")
    dividends = download_dividends(tickers)

    price_path    = RAW_DATA_DIR / "bdc_prices.csv"
    dividend_path = RAW_DATA_DIR / "bdc_dividends.csv"

    save_csv(prices,    price_path)
    save_csv(dividends, dividend_path)

    print(f"\n{'─'*55}")
    print(f"  Saved {len(prices):,} price rows    → {price_path.relative_to(price_path.parents[3])}")
    print(f"  Saved {len(dividends):,} dividend rows → {dividend_path.relative_to(dividend_path.parents[3])}")
    print(f"{'─'*55}\n")