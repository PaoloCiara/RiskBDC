"""
build_features.py
─────────────────
Builds the engineered feature set from raw price, dividend, and macro data.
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
    df["nav_proxy"] = df["rolling_max_252d"]
    df["discount_to_nav_proxy"] = (df[close_col] - df["nav_proxy"]) / df["nav_proxy"]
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


# ── Master builder ─────────────────────────────────────────────────────────

def build_all_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    df = build_price_features(prices)
    df = build_dividend_features(df, dividends)
    df = build_macro_features(df, rates)

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"
    df = df.dropna(subset=[close_col])

    return df