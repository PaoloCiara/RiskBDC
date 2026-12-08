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

# A cut must take the regular run-rate at least this far below its recent floor
DIV_CUT_THRESHOLD = 0.05


def build_regular_dividends(dividends: pd.DataFrame) -> pd.DataFrame:
    """
    Quarterly *regular* dividend run-rate per ticker, plus a cut label.

    Supplementals and specials are excluded so they don't register as cuts:
      - payments < 40% of the quarter's largest are treated as supplementals
      - monthly payers (≥3 large payments): regular = smallest payment that
        is ≥60% of the quarter's median, × 3
        (a supplemental paid alongside a monthly one only raises one payment)
      - quarterly payers: regular = largest payment in the quarter
    The in-progress quarter (after the last full quarter of data) is dropped.

    Label `reg_div_cut` at quarter q (uses FUTURE data — never a feature):
      max(run_rate[q], run_rate[q+1]) < (1 - 5%) × min(run_rate[q-3..q-1])
    i.e. the regular rate drops below its recent floor and stays there.
    Known noise: yfinance sometimes merges a supplemental into the regular
    payment (e.g. CSWC before its 2025 switch to monthly).

    Returns: ticker, quarter, quarter_end, reg_run_rate, reg_div_cut,
             div_growth_1q, div_growth_1y  (growth uses past data only)
    """
    divs = dividends.copy()
    divs["date"] = pd.to_datetime(divs["date"])
    divs["quarter"] = divs["date"].dt.to_period("Q")
    last_full_q = (divs["date"].max() + pd.Timedelta(days=1)).to_period("Q") - 1
    divs = divs[divs["quarter"] <= last_full_q]

    def _regular(g: pd.DataFrame) -> float:
        big = g.loc[g["dividend"] >= 0.4 * g["dividend"].max(), "dividend"]
        if len(big) >= 3:
            # Monthly payer: drop small supplementals (< 60% of the typical
            # payment); the min of the rest catches a cut made mid-quarter
            regular = big[big >= 0.6 * big.median()]
            return regular.min() * 3
        return big.max()

    reg = (
        divs.groupby(["ticker", "quarter"])
        .apply(_regular, include_groups=False)
        .rename("reg_run_rate")
        .reset_index()
    )

    frames = []
    for ticker, g in reg.groupby("ticker"):
        g = g.set_index("quarter").reindex(
            pd.period_range(g["quarter"].min(), g["quarter"].max(), freq="Q")
        )
        rr = g["reg_run_rate"]
        floor_back = pd.concat([rr.shift(k) for k in (1, 2, 3)], axis=1).min(axis=1, skipna=False)
        level_fwd = pd.concat([rr, rr.shift(-1)], axis=1).max(axis=1, skipna=False)
        g["reg_div_cut"] = (level_fwd < (1 - DIV_CUT_THRESHOLD) * floor_back).astype(float)
        g.loc[floor_back.isna() | level_fwd.isna(), "reg_div_cut"] = np.nan
        g["div_growth_1q"] = rr.pct_change(1, fill_method=None)
        g["div_growth_1y"] = rr.pct_change(4, fill_method=None)
        g["ticker"] = ticker
        frames.append(g.rename_axis("quarter").reset_index())

    out = pd.concat(frames, ignore_index=True)
    out["quarter_end"] = out["quarter"].dt.end_time.dt.normalize()
    return out[["ticker", "quarter", "quarter_end", "reg_run_rate",
                "reg_div_cut", "div_growth_1q", "div_growth_1y"]]


def build_dividend_features(
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
) -> pd.DataFrame:
    """
    Daily dividend features (past data only):
      trailing_12m_div, trailing_div_yield (vs raw close),
      quarterly_div (regular run-rate), div_growth_1q, div_growth_1y
    Quarterly values are joined from the END of their quarter, when the
    quarter's payments are all known.
    """
    divs = dividends.copy()
    divs["date"] = pd.to_datetime(divs["date"])
    divs = divs.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ── Trailing 12-month dividend, per ticker ────────────────────────────
    trailing_frames = []
    for ticker, grp in divs.groupby("ticker"):
        g = grp.set_index("date")["dividend"].sort_index()
        trailing = g.rolling("365D").sum().reset_index()
        trailing.columns = ["date", "trailing_12m_div"]
        trailing["ticker"] = ticker
        trailing_frames.append(trailing)
    divs_trailing = pd.concat(trailing_frames, ignore_index=True)

    prices_out = prices.copy()
    prices_out["date"] = pd.to_datetime(prices_out["date"])
    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        divs_trailing.sort_values("date"),
        on="date",
        by="ticker",
        direction="backward",
    )
    # Raw dividends ÷ raw price (adj_close is already dividend-adjusted)
    prices_out["trailing_div_yield"] = prices_out["trailing_12m_div"] / prices_out["close"]

    # ── Regular run-rate, joined at quarter end ───────────────────────────
    reg = build_regular_dividends(divs)
    reg_merge = (
        reg[["ticker", "quarter_end", "reg_run_rate", "div_growth_1q", "div_growth_1y"]]
        .rename(columns={"quarter_end": "date", "reg_run_rate": "quarterly_div"})
        .sort_values("date")
    )
    prices_out = pd.merge_asof(
        prices_out.sort_values("date"),
        reg_merge,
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

    # NII coverage of the REGULAR dividend for the same calendar quarter
    reg = build_regular_dividends(dividends)[["ticker", "quarter", "reg_run_rate"]]
    nav["quarter"] = nav["date"].dt.to_period("Q")
    nav = nav.merge(reg, on=["ticker", "quarter"], how="left")
    if "nii_per_share" not in nav.columns:
        nav["nii_per_share"] = np.nan
    nav["nii_div_coverage"] = nav["nii_per_share"] / nav["reg_run_rate"]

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