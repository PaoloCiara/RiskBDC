"""
src/bdc_lab/features/build_features.py
Feature engineering for the BDC analytics platform.

Builds three feature sets from raw data:
  1. Price features   — returns, volatility, momentum, drawdown
  2. Dividend features — yield, coverage proxy, dividend growth / cuts
  3. Macro features   — rate levels, spreads, curve slope, rate change
"""

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# 1.  PRICE FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily price-based features for each BDC ticker.

    Input columns expected: date, close, adj_close (optional), ticker
    Added columns:
        daily_return      — pct change of adj_close (or close)
        rolling_vol_21d   — 21-day rolling std of daily_return
        rolling_vol_63d   — 63-day rolling std (quarter)
        price_ma_20       — 20-day SMA
        price_ma_60       — 60-day SMA
        price_ma_200      — 200-day SMA (trend filter)
        ma_cross          — 1 when price_ma_20 > price_ma_60 (golden cross)
        drawdown_252d     — drawdown from 252-day rolling high
        momentum_21d      — 21-day total return (price momentum)
        momentum_63d      — 63-day total return
    """
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"

    g = df.groupby("ticker", sort=False)[close_col]

    # Returns & volatility
    df["daily_return"]    = g.pct_change()
    df["rolling_vol_21d"] = (
        df.groupby("ticker")["daily_return"].transform(lambda s: s.rolling(21).std())
    )
    df["rolling_vol_63d"] = (
        df.groupby("ticker")["daily_return"].transform(lambda s: s.rolling(63).std())
    )

    # Moving averages
    df["price_ma_20"]  = g.transform(lambda s: s.rolling(20).mean())
    df["price_ma_60"]  = g.transform(lambda s: s.rolling(60).mean())
    df["price_ma_200"] = g.transform(lambda s: s.rolling(200).mean())

    # Golden / death cross signal
    df["ma_cross"] = (df["price_ma_20"] > df["price_ma_60"]).astype(int)

    # Drawdown from rolling 252-day high
    df["drawdown_252d"] = g.transform(
        lambda s: s / s.rolling(252, min_periods=1).max() - 1
    )

    # Momentum
    df["momentum_21d"] = g.transform(lambda s: s.pct_change(21))
    df["momentum_63d"] = g.transform(lambda s: s.pct_change(63))

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DIVIDEND FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def build_dividend_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join dividend data onto a daily price frame and compute dividend-based
    features.  Returns the price frame with extra columns.

    Added columns:
        trailing_annual_div   — sum of dividends paid in trailing 252 calendar days
        dividend_yield        — trailing_annual_div / close price
        div_growth_yoy        — YoY growth in trailing annual dividend
        div_cut               — 1 if trailing_annual_div dropped vs prior year
        days_since_last_div   — days elapsed since most recent ex-dividend date
        div_per_period        — most recent single dividend payment amount
    """
    prices = prices.copy()
    dividends = dividends.copy()

    prices["date"]    = pd.to_datetime(prices["date"])
    dividends["date"] = pd.to_datetime(dividends["date"])

    close_col = "adj_close" if "adj_close" in prices.columns else "close"

    result_frames: list[pd.DataFrame] = []

    for ticker, price_df in prices.groupby("ticker", sort=False):
        div_df = dividends[dividends["ticker"] == ticker].copy()
        price_df = price_df.sort_values("date").reset_index(drop=True)

        if div_df.empty:
            # Fill dividend features with NaN for this ticker
            for col in ["trailing_annual_div", "dividend_yield", "div_growth_yoy",
                        "div_cut", "days_since_last_div", "div_per_period"]:
                price_df[col] = np.nan
            result_frames.append(price_df)
            continue

        div_df = div_df.sort_values("date").reset_index(drop=True)

        # For each price date, compute trailing 252-day dividend sum
        trailing: list[float] = []
        last_div_dates: list[pd.Timestamp] = []
        last_div_amounts: list[float] = []

        for row_date in price_df["date"]:
            window_start = row_date - pd.Timedelta(days=252)
            mask = (div_df["date"] > window_start) & (div_df["date"] <= row_date)
            window_divs = div_df.loc[mask]
            trailing.append(window_divs["dividend"].sum() if not window_divs.empty else 0.0)

            past_divs = div_df[div_df["date"] <= row_date]
            if past_divs.empty:
                last_div_dates.append(pd.NaT)
                last_div_amounts.append(np.nan)
            else:
                last_div_dates.append(past_divs["date"].iloc[-1])
                last_div_amounts.append(past_divs["dividend"].iloc[-1])

        price_df["trailing_annual_div"] = trailing
        price_df["div_per_period"]      = last_div_amounts

        # Dividend yield
        price_df["dividend_yield"] = (
            price_df["trailing_annual_div"] / price_df[close_col].replace(0, np.nan)
        )

        # Days since last dividend
        price_df["days_since_last_div"] = (
            price_df["date"] - pd.to_datetime(last_div_dates)
        ).dt.days

        # YoY dividend growth and cut flag
        # Shift trailing_annual_div by ~252 trading rows (approx 1 year)
        price_df["_div_lag252"] = price_df["trailing_annual_div"].shift(252)
        price_df["div_growth_yoy"] = (
            (price_df["trailing_annual_div"] - price_df["_div_lag252"])
            / price_df["_div_lag252"].replace(0, np.nan)
        )
        price_df["div_cut"] = (
            (price_df["trailing_annual_div"] < price_df["_div_lag252"]).astype(float)
        )
        price_df.drop(columns=["_div_lag252"], inplace=True)

        result_frames.append(price_df)

    return pd.concat(result_frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MACRO / RATE FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def build_macro_features(
    price_df: pd.DataFrame,
    macro_wide: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge wide-format macro rates into the daily BDC frame and compute
    derived macro features.

    Expected macro_wide columns (from ingest_rates.py pivot):
        date, sofr, fed_funds, 10y_treasury, 2y_treasury, hy_spread, ig_spread

    Added columns:
        sofr_chg_21d         — 21-day change in SOFR (floating rate pressure)
        curve_slope          — 10y_treasury - 2y_treasury (yield curve slope)
        hy_spread_chg_21d    — 21-day change in HY spread (credit stress indicator)
        sofr_zscore_252d     — z-score of SOFR over trailing 252 days
        hy_spread_zscore_252d— z-score of HY spread over trailing 252 days
    """
    price_df   = price_df.copy()
    macro_wide = macro_wide.copy()

    price_df["date"]   = pd.to_datetime(price_df["date"])
    macro_wide["date"] = pd.to_datetime(macro_wide["date"])

    # Forward-fill macro data (FRED has gaps on weekends/holidays)
    macro_wide = (
        macro_wide.set_index("date")
        .resample("D").last()
        .fillna(method="ffill")
        .reset_index()
    )

    # Derived macro features computed once on the macro frame
    if "sofr" in macro_wide.columns:
        macro_wide["sofr_chg_21d"]          = macro_wide["sofr"].diff(21)
        macro_wide["sofr_zscore_252d"]       = (
            (macro_wide["sofr"] - macro_wide["sofr"].rolling(252).mean())
            / macro_wide["sofr"].rolling(252).std()
        )

    if "10y_treasury" in macro_wide.columns and "2y_treasury" in macro_wide.columns:
        macro_wide["curve_slope"] = macro_wide["10y_treasury"] - macro_wide["2y_treasury"]

    if "hy_spread" in macro_wide.columns:
        macro_wide["hy_spread_chg_21d"]     = macro_wide["hy_spread"].diff(21)
        macro_wide["hy_spread_zscore_252d"] = (
            (macro_wide["hy_spread"] - macro_wide["hy_spread"].rolling(252).mean())
            / macro_wide["hy_spread"].rolling(252).std()
        )

    # Merge onto price frame (as_of join — each price date gets the most recent macro obs)
    merged = pd.merge_asof(
        price_df.sort_values("date"),
        macro_wide.sort_values("date"),
        on="date",
        direction="backward",
    )

    return merged.sort_values(["ticker", "date"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  COMBINED PIPELINE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def build_all_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    macro_wide: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Convenience function that runs all three feature-building steps in order.
    Pass macro_wide=None to skip macro features (useful if FRED key not yet set).
    """
    df = build_price_features(prices)
    df = build_dividend_features(df, dividends)

    if macro_wide is not None and not macro_wide.empty:
        df = build_macro_features(df, macro_wide)

    return df