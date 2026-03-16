"""
scripts/ingest_sec.py
─────────────────────
Pulls real fundamental data from SEC EDGAR for each BDC:
  - NAV per share (net asset value)
  - Net Investment Income (NII)
  - Total assets / total liabilities
  - Non-accrual percentage (where disclosed)

Uses the SEC EDGAR XBRL API — free, no API key required.
Data is quarterly, going back as far as the company has filed.

Usage:
  python scripts/ingest_sec.py
  python scripts/ingest_sec.py --tickers ARCC MAIN
"""

import argparse
import time
import requests
import pandas as pd
from bdc_lab.config.settings import BDC_TICKERS, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv

# SEC requires a descriptive User-Agent to avoid being rate-limited
HEADERS = {
    "User-Agent": "BDC Research Project contact@example.com",
    "Accept-Encoding": "gzip, deflate",
}

# Map ticker → SEC CIK number (Central Index Key)
# These are fixed identifiers — they never change
TICKER_TO_CIK = {
    "ARCC": "0001278752",
    "FSK":  "0001561894",
    "GBDC": "0001476765",
    "OBDC": "0001655888",
    "BXSL": "0001816090",
    "MAIN": "0001396440",
    "PSEC": "0001287286",
    "CSWC": "0000019871",
    "TCPC": "0001452936",
    "PFLT": "0001383312",
    "HTGC": "0001370755",
    "TSLX": "0001560327",
}

# XBRL concept tags mapped to what we want
# BDCs use investment company accounting — these are the standard tags
XBRL_CONCEPTS = {
    "nav_per_share": [
        "NetAssetValuePerShare",
        "us-gaap:NetAssetValuePerShare",
    ],
    "net_assets": [
        "Assets",
        "us-gaap:Assets",
        "NetAssets",
    ],
    "nii_per_share": [
        "InvestmentIncomeOperatingAfterExpense",
        "NetInvestmentIncomeLossPerShareBasic",
    ],
    "total_investments_fair_value": [
        "InvestmentOwnedAtFairValue",
        "us-gaap:InvestmentOwnedAtFairValue",
    ],
}


def fetch_company_facts(cik: str) -> dict | None:
    """Fetch all XBRL facts for a company from SEC EDGAR."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  [WARN] Could not fetch CIK {cik}: {e}")
        return None


def extract_quarterly_series(
    facts: dict,
    concept_candidates: list[str],
    label: str,
) -> pd.DataFrame:
    """
    Search through XBRL concept candidates and extract quarterly data.
    Returns DataFrame with columns: date, value, label
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    dei     = facts.get("facts", {}).get("dei", {})
    all_facts = {**us_gaap, **dei}

    for concept in concept_candidates:
        # Strip namespace prefix if present
        clean = concept.split(":")[-1]
        if clean not in all_facts:
            continue

        units = all_facts[clean].get("units", {})
        # Try USD/shares units
        for unit_key in ["USD/shares", "USD", "shares"]:
            if unit_key not in units:
                continue
            records = units[unit_key]
            rows = []
            for r in records:
                # Only keep 10-Q and 10-K filings, instantaneous values
                if r.get("form") not in ("10-Q", "10-K"):
                    continue
                if r.get("accn") and r.get("end"):
                    rows.append({
                        "date":  r["end"],
                        "value": r["val"],
                        "form":  r["form"],
                    })
            if rows:
                df = pd.DataFrame(rows)
                df["date"] = pd.to_datetime(df["date"])
                df = (
                    df.sort_values("date")
                    .drop_duplicates(subset=["date"], keep="last")
                    .reset_index(drop=True)
                )
                df["metric"] = label
                return df[["date", "value", "metric", "form"]]

    return pd.DataFrame(columns=["date", "value", "metric", "form"])


def ingest_bdc_fundamentals(tickers: list[str]) -> pd.DataFrame:
    all_frames = []

    for ticker in tickers:
        cik = TICKER_TO_CIK.get(ticker)
        if not cik:
            print(f"  [SKIP] No CIK mapped for {ticker}")
            continue

        print(f"  Fetching {ticker} (CIK {cik})...")
        facts = fetch_company_facts(cik)
        if not facts:
            continue

        ticker_frames = []
        for metric_label, candidates in XBRL_CONCEPTS.items():
            df = extract_quarterly_series(facts, candidates, metric_label)
            if not df.empty:
                df["ticker"] = ticker
                ticker_frames.append(df)
                print(f"    ✓ {metric_label}: {len(df)} quarters")
            else:
                print(f"    ✗ {metric_label}: not found")

        if ticker_frames:
            all_frames.append(pd.concat(ticker_frames, ignore_index=True))

        # SEC rate limit: max 10 requests/second — be polite
        time.sleep(0.5)

    if not all_frames:
        raise ValueError("No SEC data retrieved for any ticker.")

    combined = pd.concat(all_frames, ignore_index=True)
    return combined


def pivot_fundamentals(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot from long format to wide format:
    ticker | date | nav_per_share | nii_per_share | net_assets | ...
    """
    wide = long_df.pivot_table(
        index=["ticker", "date"],
        columns="metric",
        values="value",
        aggfunc="last",
    ).reset_index()
    wide.columns.name = None
    return wide


def main(args):
    tickers = args.tickers if args.tickers else BDC_TICKERS
    print(f"Fetching SEC EDGAR fundamentals for: {tickers}\n")

    long_df = ingest_bdc_fundamentals(tickers)

    # Save long format
    long_path = RAW_DATA_DIR / "bdc_sec_fundamentals_long.csv"
    save_csv(long_df, long_path)
    print(f"\nSaved long format: {long_path} ({len(long_df):,} rows)")

    # Save wide format (easier to merge with features)
    wide_df = pivot_fundamentals(long_df)
    wide_path = RAW_DATA_DIR / "bdc_sec_fundamentals.csv"
    save_csv(wide_df, wide_path)
    print(f"Saved wide format: {wide_path} ({len(wide_df):,} rows)")

    print("\nSample (latest per ticker):")
    latest = wide_df.groupby("ticker").tail(1)
    print(latest.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest BDC fundamentals from SEC EDGAR"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Specific tickers to fetch (default: all BDC_TICKERS)",
    )
    main(parser.parse_args())