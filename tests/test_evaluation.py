"""Tests for the time-ordered cross-validation used by every model."""

import numpy as np
import pandas as pd
import pytest

from bdc_lab.models.evaluation import cross_validate, date_folds


def _panel(n_periods=40, n_tickers=6, seed=0):
    rng = np.random.default_rng(seed)
    keys = pd.period_range("2015Q1", periods=n_periods, freq="Q")
    df = pd.DataFrame(
        [(k, f"T{i}") for k in keys for i in range(n_tickers)], columns=["key", "ticker"]
    )
    df["x"] = rng.normal(size=len(df))
    df["noise"] = rng.normal(size=len(df))
    return df


@pytest.mark.parametrize("gap", [0, 1, 3])
def test_folds_are_out_of_time_with_gap(gap):
    df = _panel()
    for tr, va in date_folds(df["key"], n_splits=5, gap=gap):
        tr_keys, va_keys = set(df["key"].iloc[tr]), set(df["key"].iloc[va])
        assert not tr_keys & va_keys                              # no period in both
        assert max(tr_keys) < min(va_keys)                        # train strictly earlier
        assert (min(va_keys) - max(tr_keys)).n == gap + 1         # gap periods skipped


def test_all_tickers_of_a_period_share_a_fold():
    df = _panel()
    for _, va in date_folds(df["key"], n_splits=5, gap=1):
        counts = df.iloc[va].groupby("key").size()
        assert (counts == df["ticker"].nunique()).all()


def test_detects_real_signal_and_rejects_noise():
    df = _panel(n_periods=60, n_tickers=8)
    df["y"] = 0.5 * df["x"] + 0.1 * df["noise"]
    res = cross_validate(df, ["x"], "y", "key", task="regression",
                         baseline_scores={"no change": 0.0, "noise": "noise"}, gap=1)
    assert res.beats_baseline
    assert res.models[res.best]["spearman"] > 0.8

    df["y"] = df["noise"]                    # target unrelated to the feature
    df["y_rank"] = df["noise"]               # a baseline that IS the target
    res = cross_validate(df, ["x"], "y", "key", task="regression",
                         baseline_scores={"oracle": "y_rank"}, gap=1)
    assert not res.beats_baseline
