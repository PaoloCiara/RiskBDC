"""
scripts/ingest_sec.py
─────────────────────
Pulls quarterly fundamentals from SEC EDGAR (XBRL company facts) for each BDC:
  - nav_per_share                 NAV per share (balance sheet, instant)
  - net_assets                    Total net assets / stockholders' equity (instant)
  - total_investments_fair_value  Portfolio at fair value (instant)
  - nii                           Net investment income for the quarter (USD)
  - nii_per_share                 nii / shares outstanding (derived)

Point-in-time rule: a quarter's value usually appears in several filings
(the original 10-Q/10-K plus later comparatives or restatements). We keep the
value from the EARLIEST filing and record its `filed` date, i.e. what the
market actually knew and when. Use `nav_filed` to avoid look-ahead bias.

Uses the free SEC EDGAR API (no key). SEC asks for a User-Agent with contact
details: set SEC_USER_AGENT in .env, e.g. "bdc-lab research you@domain.com".

Usage:
  python scripts/ingest_sec.py
  python scripts/ingest_sec.py --tickers ARCC MAIN
"""

import argparse
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from bdc_lab.config.settings import BDC_TICKERS, PROJECT_ROOT, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv

load_dotenv(PROJECT_ROOT / ".env")

HEADERS = {
    "User-Agent": os.getenv("SEC_USER_AGENT", "bdc-lab research script"),
    "Accept-Encoding": "gzip, deflate",
}

# Ticker → (SEC CIK, expected substring of the registrant name).
# Verified against https://www.sec.gov/files/company_tickers.json (Dec 2026).
# The name check guards against pulling another company's filings.
TICKER_TO_CIK = {
    "ARCC": ("0001287750", "ARES CAPITAL"),
    "FSK":  ("0001422183", "FS KKR"),
    "GBDC": ("0001476765", "GOLUB CAPITAL BDC"),
    "OBDC": ("0001655888", "BLUE OWL CAPITAL CORP"),
    "BXSL": ("0001736035", "BLACKSTONE SECURED LENDING"),
    "MAIN": ("0001396440", "MAIN STREET CAPITAL"),
    "PSEC": ("0001287032", "PROSPECT CAPITAL"),
    "CSWC": ("0000017313", "CAPITAL SOUTHWEST"),
    "TCPC": ("0001370755", "TCP CAPITAL"),
    "PFLT": ("0001504619", "PENNANTPARK FLOATING RATE"),
    "HTGC": ("0001280784", "HERCULES CAPITAL"),
    "TSLX": ("0001508655", "SIXTH STREET SPECIALTY LENDING"),
}

FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A")

# 10-K deadline is ≤90 days after period end; anything filed later than this
# is a comparative restated in a subsequent report, not the original filing.
MAX_ORIGINAL_FILING_LAG_DAYS = 90

# Balance-sheet (instant) metrics: candidate us-gaap concepts in priority order.
INSTANT_CONCEPTS = {
    "nav_per_share": (["NetAssetValuePerShare"], "USD/shares"),
    "net_assets": (["StockholdersEquity", "AssetsNet"], "USD"),
    "total_investments_fair_value": (["InvestmentOwnedAtFairValue"], "USD"),
}

# Income-statement (duration) metrics.
DURATION_CONCEPTS = {
    "nii": (
        [
            "InvestmentIncomeOperatingAfterExpenseAndTax",
            "InvestmentIncomeOperatingAfterExpense",
            "NetInvestmentIncome",
        ],
        "USD",
    ),
}


def fetch_company_facts(cik: str) -> dict | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  [WARN] Could not fetch CIK {cik}: {e}")
        return None


def _records(facts: dict, concepts: list[str], unit: str) -> pd.DataFrame:
    """All 10-Q/10-K records for the candidate concepts, earlier candidates winning ties."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    frames = []
    for priority, concept in enumerate(concepts):
        recs = us_gaap.get(concept, {}).get("units", {}).get(unit, [])
        df = pd.DataFrame(recs)
        if df.empty:
            continue
        df = df[df["form"].isin(FORMS)].copy()
        df["priority"] = priority
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    if "start" in df.columns:
        df["start"] = pd.to_datetime(df["start"])
    return df


def _first_reported(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Keep the earliest-filed value per key (ties → preferred concept)."""
    return (
        df.sort_values(["filed", "priority"])
        .drop_duplicates(subset=keys, keep="first")
        .sort_values(keys)
    )


def extract_instant(facts: dict, concepts: list[str], unit: str) -> pd.DataFrame:
    df = _records(facts, concepts, unit)
    if df.empty:
        return df
    # Balance-sheet levels must be positive; some filers tag a negative
    # equity component with the same concept (seen in HTGC filings).
    df = df[df["end"].dt.is_quarter_end & (df["val"] > 0)]
    df = _first_reported(df, ["end"])
    return df[["end", "val", "form", "filed"]]


def extract_quarterly_duration(facts: dict, concepts: list[str], unit: str) -> pd.DataFrame:
    """
    Quarterly values for a flow metric. 10-Ks only report the full fiscal year,
    so Q4 is derived as FY minus the three reported quarters.
    """
    df = _records(facts, concepts, unit)
    if df.empty or "start" not in df.columns:
        return pd.DataFrame()
    df["days"] = (df["end"] - df["start"]).dt.days

    q = _first_reported(df[df["days"].between(80, 100)], ["start", "end"])
    q = q[["start", "end", "val", "form", "filed"]]

    fy = _first_reported(df[df["days"].between(350, 380)], ["start", "end"])
    derived = []
    have = set(q["end"])
    for _, y in fy.iterrows():
        if y["end"] in have:
            continue
        inside = q[(q["start"] >= y["start"]) & (q["end"] < y["end"])]
        if len(inside) == 3:
            derived.append({
                "start": inside["end"].max() + pd.Timedelta(days=1),
                "end": y["end"],
                "val": y["val"] - inside["val"].sum(),
                "form": y["form"],
                "filed": y["filed"],
            })
    if derived:
        q = pd.concat([q, pd.DataFrame(derived)], ignore_index=True)
    q = q[q["end"].dt.is_quarter_end]
    return q.sort_values("end")[["end", "val", "form", "filed"]]


def ingest_bdc_fundamentals(tickers: list[str]) -> pd.DataFrame:
    all_frames = []
    for ticker in tickers:
        if ticker not in TICKER_TO_CIK:
            print(f"  [SKIP] No CIK mapped for {ticker}")
            continue
        cik, expected_name = TICKER_TO_CIK[ticker]
        facts = fetch_company_facts(cik)
        if not facts:
            continue

        entity = facts.get("entityName", "")
        print(f"  {ticker} (CIK {cik}) → {entity}")
        if expected_name not in entity.upper():
            print(f"    [ERROR] registrant name mismatch, expected '{expected_name}' — skipping")
            continue

        jobs = [(m, extract_instant, c, u) for m, (c, u) in INSTANT_CONCEPTS.items()]
        jobs += [(m, extract_quarterly_duration, c, u) for m, (c, u) in DURATION_CONCEPTS.items()]
        for metric, fn, concepts, unit in jobs:
            df = fn(facts, concepts, unit)
            if df.empty:
                print(f"    ✗ {metric}: not found")
                continue
            df = df.rename(columns={"end": "date", "val": "value"})
            df["metric"] = metric
            df["ticker"] = ticker
            all_frames.append(df)
            print(f"    ✓ {metric}: {len(df)} quarters "
                  f"({df['date'].min().date()} → {df['date'].max().date()})")

        time.sleep(0.2)  # SEC limit is 10 req/s

    if not all_frames:
        raise ValueError("No SEC data retrieved for any ticker.")
    return pd.concat(all_frames, ignore_index=True)[
        ["date", "value", "metric", "form", "filed", "ticker"]
    ]


def pivot_fundamentals(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Wide format, one row per ticker × quarter-end:
    ticker | date | nav_per_share | net_assets | total_investments_fair_value |
    nii | nii_per_share | nav_filed | nav_available_date
    """
    wide = long_df.pivot_table(
        index=["ticker", "date"], columns="metric", values="value", aggfunc="first"
    ).reset_index()
    wide.columns.name = None

    nav_filed = (
        long_df[long_df["metric"] == "nav_per_share"]
        .set_index(["ticker", "date"])["filed"]
        .rename("nav_filed")
    )
    wide = wide.merge(nav_filed, on=["ticker", "date"], how="left")

    # When the first XBRL record of a quarter is a comparative in a much later
    # filing (common before BDCs had to tag 10-Qs in ~2022), the original
    # report was public far earlier. Use a conservative quarter-end + 90 days.
    lag_days = (wide["nav_filed"] - wide["date"]).dt.days
    wide["nav_available_date"] = wide["nav_filed"].where(
        lag_days <= MAX_ORIGINAL_FILING_LAG_DAYS,
        wide["date"] + pd.Timedelta(days=MAX_ORIGINAL_FILING_LAG_DAYS),
    )

    if {"nii", "net_assets", "nav_per_share"}.issubset(wide.columns):
        shares = wide["net_assets"] / wide["nav_per_share"]
        wide["nii_per_share"] = wide["nii"] / shares

    cols = ["ticker", "date", "nav_per_share", "net_assets",
            "total_investments_fair_value", "nii", "nii_per_share",
            "nav_filed", "nav_available_date"]
    return wide[[c for c in cols if c in wide.columns]].sort_values(["ticker", "date"])


def main(args):
    tickers = args.tickers if args.tickers else BDC_TICKERS
    print(f"Fetching SEC EDGAR fundamentals for: {tickers}\n")

    long_df = ingest_bdc_fundamentals(tickers)
    long_path = RAW_DATA_DIR / "bdc_sec_fundamentals_long.csv"
    save_csv(long_df, long_path)
    print(f"\nSaved long format: {long_path} ({len(long_df):,} rows)")

    wide_df = pivot_fundamentals(long_df)
    wide_path = RAW_DATA_DIR / "bdc_sec_fundamentals.csv"
    save_csv(wide_df, wide_path)
    print(f"Saved wide format: {wide_path} ({len(wide_df):,} rows)")

    print("\nLatest quarter per ticker:")
    latest = wide_df.dropna(subset=["nav_per_share"]).groupby("ticker").tail(1)
    with pd.option_context("display.float_format", "{:,.2f}".format, "display.width", 200):
        print(latest.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest BDC fundamentals from SEC EDGAR")
    parser.add_argument("--tickers", nargs="+", default=None,
                        help="Specific tickers to fetch (default: all BDC_TICKERS)")
    main(parser.parse_args())
