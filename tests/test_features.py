"""Tests for leakage-sensitive feature logic: dividend cut labels and the NAV join."""

import numpy as np
import pandas as pd
import pytest

from bdc_lab.features.build_features import build_nav_features, build_regular_dividends


def _divs(ticker, rows):
    return pd.DataFrame(
        [{"date": pd.Timestamp(d), "dividend": v, "ticker": ticker} for d, v in rows]
    )


def _quarterly(ticker, start, amounts):
    dates = pd.date_range(start, periods=len(amounts), freq="QE") - pd.Timedelta(days=15)
    return _divs(ticker, list(zip(dates, amounts)))


def _monthly(ticker, start, amounts):
    dates = pd.date_range(start, periods=len(amounts), freq="ME") - pd.Timedelta(days=5)
    return _divs(ticker, list(zip(dates, amounts)))


def _cuts(reg, ticker):
    g = reg[reg["ticker"] == ticker]
    return [str(q) for q in g.loc[g["reg_div_cut"] == 1, "quarter"]]


def test_quarterly_real_cut_is_labelled_at_onset():
    d = _quarterly("AAA", "2020-03-31", [0.50] * 6 + [0.40] * 6)
    assert _cuts(build_regular_dividends(d), "AAA") == ["2021Q3"]


def test_separate_supplemental_is_not_a_cut():
    # Regular 0.50 every quarter, plus a small supplemental in some quarters
    d = _quarterly("AAA", "2020-03-31", [0.50] * 12)
    supp = _divs("AAA", [("2020-08-01", 0.08), ("2021-02-01", 0.10), ("2021-08-01", 0.05)])
    assert _cuts(build_regular_dividends(pd.concat([d, supp])), "AAA") == []


def test_one_off_special_summed_into_payment_is_not_a_cut():
    # A special lifts one payment, then the regular rate resumes
    d = _quarterly("AAA", "2020-03-31", [0.34, 0.34, 0.34, 0.59, 0.34, 0.34, 0.34, 0.34])
    assert _cuts(build_regular_dividends(d), "AAA") == []


def test_monthly_payer_with_supplemental_and_cut():
    amounts = [0.10] * 15 + [0.08] * 12
    d = _monthly("MMM", "2020-01-31", amounts)
    supp = _divs("MMM", [("2020-06-20", 0.05), ("2020-12-20", 0.05)])
    reg = build_regular_dividends(pd.concat([d, supp]))
    rate = reg.loc[reg["ticker"] == "MMM", "reg_run_rate"].dropna()
    assert rate.iloc[:4].round(4).eq(0.30).all()    # 3 × 0.10, supplemental ignored
    assert _cuts(reg, "MMM") == ["2021Q2"]


def test_incomplete_last_quarter_is_dropped():
    # Two monthly payments into a quarter must not look like a 3x smaller rate
    d = _monthly("MMM", "2020-01-31", [0.10] * 14)   # ends with Jan + Feb 2021
    reg = build_regular_dividends(d)
    assert reg["quarter"].max() == pd.Period("2020Q4")


def test_growth_features_use_only_past_data():
    d = _quarterly("AAA", "2020-03-31", [0.50] * 6 + [0.40] * 6)
    reg = build_regular_dividends(d).set_index("quarter")
    # The cut quarter's growth is visible only from that quarter on, not before
    assert reg.loc[pd.Period("2021Q2"), "div_growth_1q"] == 0
    assert reg.loc[pd.Period("2021Q3"), "div_growth_1q"] == pytest.approx(-0.2)


# ── NAV join ───────────────────────────────────────────────────────────────

def _prices(ticker, start, end, close=10.0):
    dates = pd.bdate_range(start, end)
    return pd.DataFrame({"date": dates, "ticker": ticker, "close": close, "adj_close": close * 0.8})


def _sec(rows):
    return pd.DataFrame(rows, columns=["ticker", "date", "nav_per_share", "nii_per_share",
                                       "nav_available_date"])


def test_nav_is_not_visible_before_it_was_filed():
    prices = _prices("AAA", "2024-01-01", "2024-12-31")
    sec = _sec([
        ("AAA", "2023-12-31", 12.0, 0.4, "2024-02-20"),
        ("AAA", "2024-03-31", 11.0, 0.4, "2024-05-06"),
    ])
    out = build_nav_features(prices, sec, _quarterly("AAA", "2023-03-31", [0.4] * 8))
    out = out.set_index("date")
    assert np.isnan(out.loc["2024-02-16", "nav_per_share"])         # before first filing
    assert out.loc["2024-02-20", "nav_per_share"] == 12.0
    assert out.loc["2024-05-03", "nav_per_share"] == 12.0           # Q1 not yet filed
    assert out.loc["2024-05-06", "nav_per_share"] == 11.0


def test_discount_uses_raw_close_and_blanks_stale_nav():
    prices = _prices("AAA", "2024-01-01", "2024-12-31", close=9.0)
    sec = _sec([("AAA", "2023-12-31", 10.0, 0.4, "2024-02-20")])
    out = build_nav_features(prices, sec, _quarterly("AAA", "2023-03-31", [0.4] * 8))
    out = out.set_index("date")
    assert out.loc["2024-03-01", "discount_to_nav"] == pytest.approx(-0.10)  # 9 / 10 − 1, not adj_close
    assert np.isnan(out.loc["2024-12-02", "discount_to_nav"])               # NAV > 200 days old
