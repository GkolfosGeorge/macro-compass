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
    # Without FRED the real-yield signal falls back to the TIP proxy, labelled honestly.
    assert "real_yield_10y" not in ind.columns
    assert snap.signals["real_yields"].name == "Real Yields (TIP proxy)"
    assert snap.ism is None or pd.isna(snap.ism)


def test_load_with_fred_key_uses_no_backfill(offline, tmp_path, monkeypatch):
    """
    Exercises the FRED branch of _compute_indicators (the code that used
    fillna(method="bfill") and crashed on pandas 3). SOFR starts well after
    the daily index does: the days before its first observation must stay NaN,
    not be back-filled with a future value.

    Also checks Phase 1.1: the dead series NAPM and TEDRATE are never requested
    and no ism/ted columns exist.
    """
    first_sofr = pd.Timestamp("2012-03-01")
    requested = []

    def fake_fetch(self, series_id, name, start, force=False):
        requested.append(series_id)
        rng = np.random.default_rng(zlib.crc32(series_id.encode()))
        if series_id == "BAMLH0A0HYM2":  # short history, like the real series
            idx = pd.bdate_range("2019-01-01", periods=1000)
            return pd.Series(3.5 + rng.normal(0, 0.1, len(idx)), index=idx, name=name)
        if series_id == "SOFR":  # starts late
            idx = pd.bdate_range(first_sofr, periods=1000)
            return pd.Series(1.0 + rng.normal(0, 0.05, len(idx)), index=idx, name=name)
        idx = pd.bdate_range(START, periods=N_DAYS)
        base = {"DTB3": 1.2, "DFII10": 1.5, "DGS2": 3.0}[series_id]
        return pd.Series(base + rng.normal(0, 0.05, N_DAYS), index=idx, name=name)

    monkeypatch.setattr(MacroAnalyzer, "_fetch_fred", fake_fetch)

    a = MacroAnalyzer(cache_folder=str(tmp_path), fred_api_key="dummy")
    a.load(start=START)
    ind, hist, snap = _check_outputs(a)

    assert "NAPM" not in requested and "TEDRATE" not in requested
    for col in ("ism", "ted_spread", "ted_signal", "fra_ois_spread"):
        assert col not in ind.columns
    assert snap.ism is None and snap.ted_spread is None

    assert "sofr_tbill_spread" in ind.columns
    before = ind["sofr_tbill_spread"][: first_sofr - pd.Timedelta(days=1)]
    assert before.isna().all(), "SOFR spread was back-filled from the future"
    assert ind["sofr_tbill_spread"][first_sofr:].notna().any()

    # Phase 1.2: DFII10 is downloaded and drives the real-yield signal, labelled as such.
    assert "DFII10" in requested
    assert ind["real_yield_10y"].notna().any()
    assert ind["real_yield_pressure"].equals(ind["real_yield_zscore_100d"] / 10.0)
    assert a.get_snapshot().signals["real_yields"].name == "Real Yields (DFII10)"


    # Phase 1.3: informational 2Y / 10Y-2Y / HY OAS. Level + 1d change only.
    assert "yield_2y" in ind.columns and "curve_10y_2y" in ind.columns
    assert np.allclose(
        ind["curve_10y_2y"].dropna(), (ind["yield_10y"] - ind["yield_2y"]).dropna()
    )
    first_oas = pd.Timestamp("2019-01-01")
    assert ind["hy_oas"][: first_oas - pd.Timedelta(days=1)].isna().all()
    assert ind["hy_oas"].notna().any() and ind["hy_oas_chg_1d"].notna().any()
    for col in ("hy_oas_zscore", "hy_oas_pct"):
        assert col not in ind.columns, "short-history series must not get z-score/percentile"
    snap = a.get_snapshot()
    assert snap.hy_oas is not None and snap.yield_2y is not None


def test_eyg_is_snapshot_only_and_has_no_fallback(offline, tmp_path, monkeypatch):
    """Phase 1.4: EYG is not in the history/score, needs a real P/E, never uses a made-up one."""
    # No P/E available (yfinance disabled by the fixture): EYG must be None, not a fallback.
    a = MacroAnalyzer(cache_folder=tmp_path).load(start=START)
    ind = a.get_indicators()
    assert not [c for c in ind.columns if c.startswith("eyg") or c in ("spy_pe", "earnings_yield")]
    snap = a.get_snapshot()
    assert snap.spy_pe is None and snap.eyg is None and snap.eyg_signal is None

    # With a P/E: only the latest day gets EYG; earlier dates stay None.
    monkeypatch.setattr(MacroAnalyzer, "_fetch_spy_pe", staticmethod(lambda: 20.0))
    b = MacroAnalyzer(cache_folder=tmp_path).load(start=START)
    latest = b.get_snapshot()
    y10 = b.get_indicators()["yield_10y"].iloc[-1]
    assert latest.spy_pe == 20.0
    assert latest.eyg == pytest.approx(round(0.05 - y10 / 100.0, 4), abs=1e-4)
    assert b.get_snapshot(b.get_indicators().index[-10]).eyg is None
    # EYG must not change the classification of the latest day.
    row = b.get_indicators().iloc[-1]
    r1 = b._classify_row(row)
    r2 = b._classify_row(row.drop(labels=[c for c in row.index if c.startswith("eyg")], errors="ignore"))
    assert (r1["bull_score"], r1["bear_score"], r1["macro_score"]) == (r2["bull_score"], r2["bear_score"], r2["macro_score"])
