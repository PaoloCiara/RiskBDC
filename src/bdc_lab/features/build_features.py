"""
build_features.py
─────────────────
Builds the engineered feature set from raw price, dividend, and macro data.

Features produced
─────────────────
Price-based  : daily_return, rolling_vol_21d, price_ma_20, price_ma_60,
               drawdown_252d, price_to_ma20, price_to_ma60
Dividend     : trailing_div_yield, div_growth_1q, div_growth_1y
Macro        : sofr, fed_funds, 10y_treasury, 2y_treasury,
               yield_curve_spread (10y - 2y), hy_spread, ig_spread
Derived      : discount_to_nav_proxy  (price / rolling_max as NAV proxy)
               nii_coverage_proxy     (placeholder — filled by SEC data later)
"""

import pandas as pd
import numpy as np


# ── Price features ─────────────────────────────────────────────────────────

def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"

    # Returns & volatility
    df["daily_return"] = (
        df.groupby("ticker")[close_col].pct_change()
    )
    df["rolling_vol_21d"] = (
        df.groupby("ticker")["daily_return"]
        .transform(lambda s: s.rolling(21, min_periods=10).std())
    )

    # Moving averages
    df["price_ma_20"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(20, min_periods=10).mean())
    )
    df["price_ma_60"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(60, min_periods=30).mean())
    )

    # Price relative to moving averages (momentum signal)
    df["price_to_ma20"] = df[close_col] / df["price_ma_20"]
    df["price_to_ma60"] = df[close_col] / df["price_ma_60"]

    # Drawdown from 252-day high (credit stress proxy)
    df["rolling_max_252d"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s.rolling(252, min_periods=1).max())
    )
    df["drawdown_252d"] = df[close_col] / df["rolling_max_252d"] - 1

    # NAV proxy: use rolling 52-week high as crude NAV approximation
    # (will be replaced by actual NAV once SEC data is added)
    df["nav_proxy"] = df["rolling_max_252d"]
    df["discount_to_nav_proxy"] = (df[close_col] - df["nav_proxy"]) / df["nav_proxy"]

    df = df.drop(columns=["rolling_max_252d"])
    return df


# ── Dividend features ──────────────────────────────────────────────────────

def build_dividend_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge dividend history onto the price DataFrame and compute:
    - trailing_div_yield  : trailing 12-month dividends / current price
    - div_growth_1q       : QoQ dividend growth
    - div_growth_1y       : YoY dividend growth
    - div_cut_flag        : 1 if dividend was cut vs prior quarter (training label)
    """
    close_col = "adj_close" if "adj_close" in prices.columns else "close"

    divs = dividends.copy()
    divs["date"] = pd.to_datetime(divs["date"])
    divs = divs.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Quarterly dividend per ticker
    divs["quarter"] = divs["date"].dt.to_period("Q")
    quarterly = (
        divs.groupby(["ticker", "quarter"])["dividend"]
        .sum()
        .reset_index()
        .rename(columns={"dividend": "quarterly_div"})
    )
    quarterly["quarter_date"] = quarterly["quarter"].dt.to_timestamp()

    # Quarter-over-quarter growth
    quarterly = quarterly.sort_values(["ticker", "quarter_date"])
    quarterly["div_growth_1q"] = (
        quarterly.groupby("ticker")["quarterly_div"].pct_change(1)
    )
    quarterly["div_growth_1y"] = (
        quarterly.groupby("ticker")["quarterly_div"].pct_change(4)
    )

    # Dividend cut flag (target variable for dividend model)
    quarterly["div_cut_flag"] = (
        (quarterly["div_growth_1q"] < -0.05).astype(int)
    )

    # Trailing 12-month dividend total per ticker-date
    divs_trailing = (
        divs.groupby("ticker")
        .apply(lambda g: g.set_index("date")["dividend"]
               .rolling("365D").sum()
               .reset_index())
        .reset_index(drop=True)
        .rename(columns={"dividend": "trailing_12m_div"})
    )

    # Merge onto prices (as-of join)
    prices_out = prices.copy()
    prices_out["date"] = pd.to_datetime(prices_out["date"])

    # trailing yield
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

    # merge quarterly div features
    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        quarterly[["ticker", "quarter_date", "quarterly_div",
                   "div_growth_1q", "div_growth_1y", "div_cut_flag"]]
        .rename(columns={"quarter_date": "date"})
        .sort_values("date"),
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
    """
    Pivot the long-format rates DataFrame wide and merge onto prices by date.
    Adds yield_curve_spread = 10y_treasury - 2y_treasury.
    """
    rates_wide = (
        rates.pivot_table(
            index="date", columns="series_name", values="value"
        )
        .reset_index()
    )
    rates_wide.columns.name = None
    rates_wide["date"] = pd.to_datetime(rates_wide["date"])

    # Yield curve spread (inversion = credit stress signal)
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


# ── Master feature builder ─────────────────────────────────────────────────

def build_all_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Full pipeline: price → dividend → macro features.
    Returns a single wide DataFrame ready for modeling.
    """
    df = build_price_features(prices)
    df = build_dividend_features(df, dividends)
    df = build_macro_features(df, rates)

    # Sort and clean
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Drop rows missing the close price (shouldn't happen, but safety check)
    close_col = "adj_close" if "adj_close" in df.columns else "close"
    df = df.dropna(subset=[close_col])

    return df