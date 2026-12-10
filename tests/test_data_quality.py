"""
Phase 1.6: limited forward fill, last-observation tracking, data_quality_report().
Offline: synthetic series, _download_symbol patched.
"""

import numpy as np
import pandas as pd
import pytest

import macro_analyzer as ma_mod
from macro_analyzer import MacroAnalyzer, SYMBOLS, FFILL_LIMITS
from test_smoke import START, N_DAYS, _synthetic_series

LAST_DAY = pd.bdate_range(START, periods=N_DAYS)[-1]


@pytest.fixture
def patched(monkeypatch):
    """Synthetic data with three deliberate defects:
       - oil (CL=F):      download fails            -> missing
       - dxy (DX-Y.NB):    stops 10 business days early -> stale
       - copper (HG=F):   one +80% jump             -> reported jump
    """
    def fake(symbol, start, retries=3):
        if symbol == "CL=F":
            ma_mod._DOWNLOAD_ERRORS[symbol] = "RuntimeError: boom"
            return None
        s = _synthetic_series(symbol)
        if symbol == SYMBOLS["dxy"]:
            s = s.iloc[:-10]
        if symbol == "HG=F":
            s = s.copy()
            s.iloc[1500:] *= 1.8
        return s

    monkeypatch.setattr(ma_mod, "_download_symbol", fake)

    class _NoNet:
        def __init__(self, *a, **k):
            raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(ma_mod.yf, "Ticker", _NoNet)


def test_report_flags_missing_stale_ok_and_jumps(patched, tmp_path):
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    rep = a.data_quality_report(today=LAST_DAY + pd.offsets.BDay(1))

    assert set(rep.index) == set(SYMBOLS)           # every primary series is listed
    assert rep.loc["oil", "status"] == "missing"
    assert "boom" in rep.loc["oil", "error"]        # the error is not swallowed silently
    assert rep.loc["dxy", "status"] == "stale"
    assert rep.loc["dxy", "age_bdays"] == 11
    assert rep.loc["gold", "status"] == "ok"
    assert rep.loc["gold", "age_bdays"] == 1
    assert rep.loc["copper", "n_jumps"] >= 1
    assert rep.loc["gold", "n_jumps"] == 0
    assert rep.loc["gold", "last_obs"] == LAST_DAY


def test_age_boundary_follows_ffill_limit(patched, tmp_path):
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    limit = FFILL_LIMITS["daily"]
    ok = a.data_quality_report(today=LAST_DAY + pd.offsets.BDay(limit))
    stale = a.data_quality_report(today=LAST_DAY + pd.offsets.BDay(limit + 1))
    assert ok.loc["gold", "status"] == "ok"
    assert stale.loc["gold", "status"] == "stale"


def test_stale_series_stops_being_filled_after_the_limit(patched, tmp_path):
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    ind = a.get_indicators()
    plat_last = a._last_obs["dxy"]
    assert plat_last == pd.bdate_range(START, periods=N_DAYS)[-11]
    tail = ind.loc[ind.index > plat_last]
    assert len(tail) == 10
    # DXY columns are filled for at most `limit` days, then NaN.
    col = "dxy"
    assert col in ind.columns
    filled = tail[col].notna().to_numpy()
    assert filled[: FFILL_LIMITS["daily"]].all()
    assert not filled[FFILL_LIMITS["daily"]:].any()
    # Unaffected series keep their data to the last day.
    assert ind["vix"].iloc[-1] == pytest.approx(a._prices["vix"].iloc[-1])


def test_nothing_is_filled_from_the_future(patched, tmp_path):
    """The first row of a late-starting series must stay NaN before its first observation."""
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    ind = a.get_indicators()
    first_valid = ind["yield_curve"].first_valid_index()
    assert ind.loc[:first_valid, "yield_curve"].iloc[:-1].isna().all()
