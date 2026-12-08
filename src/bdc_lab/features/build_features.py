"""
build_features.py
─────────────────
Builds the engineered feature set from raw price, dividend, macro and
SEC EDGAR fundamental (NAV) data.
"""

import pandas as pd
import numpy as np


# ── Price features ─────────────────────────────────────────────────────────

def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"

    df["daily_return"] = (
        df.groupby("ticker")[close_col].pct_change()
    )
    df["rolling_vol_21d"] = (
        df.groupby("ticker")["daily_return"]
        .transform(lambda s: s.rolling(21, min_periods=10).std())
    )
    df["price_ma_20"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(20, min_periods=10).mean())
    )
    df["price_ma_60"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(60, min_periods=30).mean())
    )
    df["price_to_ma20"] = df[close_col] / df["price_ma_20"]
    df["price_to_ma60"] = df[close_col] / df["price_ma_60"]

    df["rolling_max_252d"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(252, min_periods=1).max())
    )
    df["drawdown_252d"] = df[close_col] / df["rolling_max_252d"] - 1
    df = df.drop(columns=["rolling_max_252d"])

    return df


# ── Dividend features ──────────────────────────────────────────────────────

def build_dividend_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
) -> pd.DataFrame:
    close_col = "adj_close" if "adj_close" in prices.columns else "close"

    divs = dividends.copy()
    divs["date"] = pd.to_datetime(divs["date"])
    divs = divs.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ── Quarterly dividend aggregation ────────────────────────────────────
    divs["quarter"] = divs["date"].dt.to_period("Q")
    quarterly = (
        divs.groupby(["ticker", "quarter"])["dividend"]
        .sum()
        .reset_index()
        .rename(columns={"dividend": "quarterly_div"})
    )
    quarterly["quarter_date"] = quarterly["quarter"].dt.to_timestamp()
    quarterly = quarterly.sort_values(["ticker", "quarter_date"])

    quarterly["div_growth_1q"] = (
        quarterly.groupby("ticker")["quarterly_div"].pct_change(1)
    )
    quarterly["div_growth_1y"] = (
        quarterly.groupby("ticker")["quarterly_div"].pct_change(4)
    )
    quarterly["div_cut_flag"] = (
        (quarterly["div_growth_1q"] < -0.05).astype(int)
    )

    # ── Trailing 12-month dividend — fixed: compute per ticker separately ─
    trailing_frames = []
    for ticker, grp in divs.groupby("ticker"):
        g = grp.set_index("date")["dividend"].sort_index()
        trailing = g.rolling("365D").sum().reset_index()
        trailing.columns = ["date", "trailing_12m_div"]
        trailing["ticker"] = ticker
        trailing_frames.append(trailing)

    divs_trailing = pd.concat(trailing_frames, ignore_index=True)
    divs_trailing["date"] = pd.to_datetime(divs_trailing["date"])

    # ── Merge onto prices ─────────────────────────────────────────────────
    prices_out = prices.copy()
    prices_out["date"] = pd.to_datetime(prices_out["date"])

    # Merge trailing yield
    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        divs_trailing.sort_values("date"),
        on="date",
        by="ticker",
        direction="backward",
    )
    prices_out["trailing_div_yield"] = (
        prices_out["trailing_12m_div"] / prices_out[close_col]
    )

    # Merge quarterly div features
    quarterly_merge = (
        quarterly[["ticker", "quarter_date", "quarterly_div",
                   "div_growth_1q", "div_growth_1y", "div_cut_flag"]]
        .rename(columns={"quarter_date": "date"})
        .sort_values("date")
    )
    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        quarterly_merge,
        on="date",
        by="ticker",
        direction="backward",
    )

    return prices_out


# ── Macro features ─────────────────────────────────────────────────────────

def build_macro_features(
    prices: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    rates_wide = (
        rates.pivot_table(
            index="date", columns="series_name", values="value"
        )
        .reset_index()
    )
    rates_wide.columns.name = None
    rates_wide["date"] = pd.to_datetime(rates_wide["date"])
    # Series publish on different calendars (daily / monthly); carry the last
    # published value forward so each trading day sees the latest known rate.
    rates_wide = rates_wide.sort_values("date").ffill()

    if "10y_treasury" in rates_wide.columns and "2y_treasury" in rates_wide.columns:
        rates_wide["yield_curve_spread"] = (
            rates_wide["10y_treasury"] - rates_wide["2y_treasury"]
        )

    prices_out = prices.copy()
    prices_out["date"] = pd.to_datetime(prices_out["date"])

    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        rates_wide.sort_values("date"),
        on="date",
        direction="backward",
    )

    return prices_out


# ── NAV features (SEC EDGAR, point-in-time) ────────────────────────────────

# A NAV older than this (quarter-end → today) means quarterly filings are
# missing (pre-2022 XBRL gaps); the discount it implies is not meaningful.
MAX_NAV_AGE_DAYS = 200


def build_nav_features(
    prices: pd.DataFrame,
    sec: pd.DataFrame,
    dividends: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach the latest *publicly available* NAV to each trading day.

    A quarter's NAV is joined only from its `nav_available_date` onward, so
    the model never sees a NAV before it was filed.

    Adds: nav_per_share, nav_date, nav_age_days, discount_to_nav,
          nav_change_1q, nii_per_share, nii_div_coverage
    """
    nav = sec.copy()
    nav["date"] = pd.to_datetime(nav["date"])
    nav["nav_available_date"] = pd.to_datetime(nav["nav_available_date"])
    nav = nav.dropna(subset=["nav_per_share", "nav_available_date"])
    nav = nav.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Quarter-over-quarter NAV change, only between consecutive quarters
    prev = nav.groupby("ticker")[["date", "nav_per_share"]].shift(1)
    consecutive = (nav["date"] - prev["date"]).dt.days.between(80, 100)
    nav["nav_change_1q"] = (nav["nav_per_share"] / prev["nav_per_share"] - 1).where(consecutive)

    # NII coverage of the dividends paid in the same calendar quarter
    divs = dividends.copy()
    divs["date"] = pd.to_datetime(divs["date"])
    divs["q"] = divs["date"].dt.to_period("Q")
    q_div = divs.groupby(["ticker", "q"])["dividend"].sum().rename("q_div").reset_index()
    nav["q"] = nav["date"].dt.to_period("Q")
    nav = nav.merge(q_div, on=["ticker", "q"], how="left")
    if "nii_per_share" not in nav.columns:
        nav["nii_per_share"] = np.nan
    nav["nii_div_coverage"] = nav["nii_per_share"] / nav["q_div"]

    keep = nav[[
        "ticker", "nav_available_date", "date", "nav_per_share",
        "nav_change_1q", "nii_per_share", "nii_div_coverage",
    ]].rename(columns={"date": "nav_date", "nav_available_date": "date"})

    out = prices.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = pd.merge_asof(
        out.sort_values("date"),
        keep.sort_values("date"),
        on="date",
        by="ticker",
        direction="backward",
    )

    out["nav_age_days"] = (out["date"] - out["nav_date"]).dt.days
    fresh = out["nav_age_days"] <= MAX_NAV_AGE_DAYS
    # Discount uses the raw traded price, not the dividend-adjusted series
    out["discount_to_nav"] = (out["close"] / out["nav_per_share"] - 1).where(fresh)
    return out


# ── Master builder ─────────────────────────────────────────────────────────

def build_all_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    rates: pd.DataFrame,
    sec: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = build_price_features(prices)
    df = build_dividend_features(df, dividends)
    df = build_macro_features(df, rates)
    if sec is not None:
        df = build_nav_features(df, sec, dividends)

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"
    df = df.dropna(subset=[close_col])

    return df