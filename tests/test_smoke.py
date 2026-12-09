"""
End-to-end smoke test on synthetic data: load() -> get_snapshot() -> get_history().
Fully offline: _download_symbol, _fetch_fred and yfinance.Ticker are patched.
"""

import zlib

import numpy as np
import pandas as pd
import pytest

import macro_analyzer as ma_mod
from macro_analyzer import MacroAnalyzer

START = "2010-01-04"
N_DAYS = 2600  # ~10 years of business days: enough for the 5y z-score window

PHASES = {"early_expansion", "late_expansion", "early_contraction", "late_contraction"}
RISK_MODES = {"risk_on", "neutral", "risk_off"}


def _synthetic_series(symbol: str) -> pd.Series:
    """Deterministic fake close series for a ticker."""
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    idx = pd.bdate_range(START, periods=N_DAYS)
    t = np.arange(N_DAYS)
    if symbol == "^TNX":
        vals = 3.0 + np.sin(2 * np.pi * t / 750) + rng.normal(0, 0.03, N_DAYS)
    elif symbol == "^IRX":
        vals = 2.0 + 0.5 * np.sin(2 * np.pi * t / 900) + rng.normal(0, 0.03, N_DAYS)
    elif symbol == "^TYX":
        vals = 3.5 + np.sin(2 * np.pi * t / 750) + rng.normal(0, 0.03, N_DAYS)
    elif symbol == "^VIX":
        vals = 18 + 6 * np.sin(2 * np.pi * t / 500) + rng.normal(0, 1.0, N_DAYS)
        vals = np.clip(vals, 9, None)
    else:  # geometric random walk with mild drift
        vals = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, N_DAYS)))
    return pd.Series(vals, index=idx, name="Close")


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(
        ma_mod, "_download_symbol", lambda symbol, start, retries=3: _synthetic_series(symbol)
    )

    class _NoNetworkTicker:
        def __init__(self, *a, **k):
            raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(ma_mod.yf, "Ticker", _NoNetworkTicker)
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", _NoNetworkTicker)


def _check_outputs(analyzer: MacroAnalyzer):
    ind = analyzer.get_indicators()
    hist = analyzer.get_history()
    snap = analyzer.get_snapshot()

    assert len(ind) > 2000
    assert hist.index.equals(ind.index)

    assert snap.date == ind.index[-1]
    assert snap.cycle_phase in PHASES
    assert snap.risk_mode in RISK_MODES
    assert 0.0 <= snap.macro_score <= 10.0
    assert 0.0 <= snap.probit_recession_prob <= 100.0
    assert set(hist["cycle_phase"].dropna().unique()) <= PHASES

    # Snapshot at an earlier date works and returns that day (or the one before).
    early = analyzer.get_snapshot(pd.Timestamp("2015-06-15"))
    assert early.date <= pd.Timestamp("2015-06-15")
    return ind, hist, snap


def test_load_without_fred_key(offline, tmp_path):
    a = MacroAnalyzer(cache_folder=str(tmp_path))
    assert a.load(start=START) is a
    ind, hist, snap = _check_outputs(a)
    # No FRED key -> FRED-derived columns must not exist.
    assert "ism" not in ind.columns
    assert snap.ism is None or pd.isna(snap.ism)


def test_load_with_fred_key_uses_no_backfill(offline, tmp_path, monkeypatch):
    """
    Exercises the FRED branch of _compute_indicators (the code that used
    fillna(method="bfill") and crashed on pandas 3). The monthly ISM series
    starts well after the daily index does: the days before its first
    observation must stay NaN, not be back-filled with a future value.

    NOTE: this test targets the current FRED series list. It must be updated
    when NAPM/TEDRATE are removed (Phase 1.1).
    """
    first_ism = pd.Timestamp("2012-03-01")

    def fake_fetch(self, series_id, name, start, force=False):
        rng = np.random.default_rng(zlib.crc32(series_id.encode()))
        if series_id == "NAPM":  # monthly, starts late
            idx = pd.date_range(first_ism, periods=100, freq="MS")
            return pd.Series(50 + rng.normal(0, 3, len(idx)), index=idx, name=name)
        idx = pd.bdate_range(START, periods=N_DAYS)
        base = {"TEDRATE": 0.4, "SOFR": 1.0, "DTB3": 1.2}[series_id]
        return pd.Series(base + rng.normal(0, 0.05, N_DAYS), index=idx, name=name)

    monkeypatch.setattr(MacroAnalyzer, "_fetch_fred", fake_fetch)

    a = MacroAnalyzer(cache_folder=str(tmp_path), fred_api_key="dummy")
    a.load(start=START)
    ind, hist, snap = _check_outputs(a)

    assert "ism" in ind.columns
    before = ind["ism"][: first_ism - pd.Timedelta(days=1)]
    assert len(before) > 0 and before.isna().all(), "ISM was back-filled from the future"
    assert ind["ism"][first_ism:].notna().all()
