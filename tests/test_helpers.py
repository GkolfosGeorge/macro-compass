"""Unit tests for the small numeric helpers. No network."""

import numpy as np
import pandas as pd
import pytest

from macro_analyzer import (
    _align_ratio,
    _roc,
    _rolling_percentile,
    _rolling_zscore,
)


# ── _rolling_zscore ──────────────────────────────────────────

def test_zscore_known_value():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    z = _rolling_zscore(s, window=5)
    # window=5 -> last point: mean=3, sample std=sqrt(2.5)
    assert z.iloc[-1] == pytest.approx(round(2 / np.sqrt(2.5), 3))


def test_zscore_min_periods_is_half_window():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    z = _rolling_zscore(s, window=4)  # min_periods = 2
    assert np.isnan(z.iloc[0])        # 1 observation: no std
    assert not np.isnan(z.iloc[1])    # 2 observations: enough


def test_zscore_constant_series_is_nan_not_inf():
    s = pd.Series([3.0] * 10)
    z = _rolling_zscore(s, window=5)
    assert z.isna().all()


def test_zscore_is_causal():
    """Appending future data must not change any past z-score."""
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=200).cumsum() + 100)
    full = _rolling_zscore(s, window=50)
    cut = _rolling_zscore(s.iloc[:120], window=50)
    pd.testing.assert_series_equal(full.iloc[:120], cut)


# ── _rolling_percentile ──────────────────────────────────────

def _daily(values_by_month_end_trend, start="2015-01-01", n_days=900):
    idx = pd.bdate_range(start, periods=n_days)
    return pd.Series(np.linspace(100, 100 + values_by_month_end_trend, n_days), index=idx)


def test_percentile_rising_series_is_100_and_early_values_nan():
    s = _daily(+50)
    p = _rolling_percentile(s, window=252)
    assert p.iloc[0] != p.iloc[0]          # NaN at the start (not enough months)
    assert p.dropna().iloc[-1] == 100.0    # new high every month


def test_percentile_falling_series_is_0():
    s = _daily(-50)
    p = _rolling_percentile(s, window=252)
    assert p.dropna().iloc[-1] == 0.0


def test_percentile_is_constant_within_a_month_until_the_month_end_label():
    """
    Inside month M the value is the one computed at the end of M-1. It only
    refreshes on the month-end label date itself (2017-03-31 is a business
    day, and that day's close is already known, so this is still causal).
    """
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=900)
    s = pd.Series(rng.normal(size=900).cumsum() + 500, index=idx)
    p = _rolling_percentile(s, window=252)
    march = p["2017-03-01":"2017-03-30"]
    assert march.nunique() == 1


def test_percentile_is_causal():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2012-01-01", periods=1200)
    s = pd.Series(rng.normal(size=1200).cumsum() + 500, index=idx)
    full = _rolling_percentile(s, window=252)
    cut_end = pd.Timestamp("2015-06-30")
    cut = _rolling_percentile(s[:cut_end], window=252)
    # Compare strictly before the last (possibly partial) month of the cut series.
    upto = pd.Timestamp("2015-05-31")
    pd.testing.assert_series_equal(
        full[:upto], cut[:upto], check_freq=False
    )


# ── _align_ratio ─────────────────────────────────────────────

def test_align_ratio_inner_join_and_zero_denominator():
    a = pd.Series([10.0, 20.0, 30.0, 40.0], index=[1, 2, 3, 4])
    b = pd.Series([2.0, 0.0, 5.0, 8.0], index=[2, 3, 4, 5])
    r = _align_ratio(a, b)
    # common index: 2, 3, 4. Index 3 has a zero denominator -> dropped.
    assert list(r.index) == [2, 4]
    assert r.loc[2] == pytest.approx(10.0)  # 20 / 2
    assert r.loc[4] == pytest.approx(8.0)   # 40 / 5


# ── _roc ─────────────────────────────────────────────────────

def test_roc():
    s = pd.Series([1.0, 2.0, 4.0, 8.0])
    r = _roc(s, 2)
    assert r.isna().tolist() == [True, True, False, False]
    assert r.iloc[2] == pytest.approx(3.0)   # 4/1 - 1
    assert r.iloc[3] == pytest.approx(3.0)   # 8/2 - 1
