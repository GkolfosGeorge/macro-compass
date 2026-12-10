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


# ── Phase 1.7: cache freshness by date, not by file age ─────────────────────

T = pd.Timestamp


def _s(last):
    return pd.Series(1.0, index=pd.bdate_range(end=T(last), periods=50))


@pytest.mark.parametrize("today,expected", [
    ("2026-12-09", "2026-12-08"),   # Wed -> Tue
    ("2026-12-07", "2026-12-04"),   # Mon -> Fri
    ("2026-12-12", "2026-12-11"),   # Sat -> Fri
    ("2026-12-13", "2026-12-11"),   # Sun -> Fri
])
def test_expected_last_business_day(today, expected):
    assert ma_mod._expected_last_bday(T(today)) == T(expected)


def test_yfinance_cache_freshness():
    fresh = ma_mod._cache_is_fresh
    today = T("2026-12-09")                      # Wed: expected last bar = Tue 12-08
    assert fresh(_s("2026-12-08"), T("2026-12-09 07:30"), today=today)       # up to date
    assert not fresh(_s("2026-12-07"), T("2026-12-09 07:30"), today=today)   # a day behind
    # Written the same day as its last bar: that bar may have been partial.
    assert not fresh(_s("2026-12-08"), T("2026-12-08 15:00"), today=today)
    # The old rule (file younger than 24h) would have accepted this one:
    assert not fresh(_s("2026-12-04"), T("2026-12-08 23:00"), today=today)


def test_fred_cache_freshness_allows_publication_lag():
    fresh = ma_mod._cache_is_fresh
    today = T("2026-12-09")
    # FRED's newest point is usually 1-2 days old: fine if the file was fetched today...
    assert fresh(_s("2026-12-07"), T("2026-12-09 06:00"), fred=True, today=today)
    # ...but a file from yesterday with the same content may be missing newer points.
    assert not fresh(_s("2026-12-07"), T("2026-12-08 06:00"), fred=True, today=today)
    # Fetched today but far behind: FRED itself is stale -> do not call it a hit.
    assert not fresh(_s("2026-11-20"), T("2026-12-09 06:00"), fred=True, today=today)


def test_load_symbol_redownloads_old_cache(tmp_path, monkeypatch):
    calls = []

    def fake(symbol, start, retries=3):
        calls.append(symbol)
        return _synthetic_series(symbol)

    monkeypatch.setattr(ma_mod, "_download_symbol", fake)
    a = MacroAnalyzer(cache_folder=str(tmp_path))
    # Cache written a minute ago, but its data ends in 2019 -> must NOT be used.
    _synthetic_series("GLD").to_frame().to_parquet(tmp_path / "gold.parquet")
    out = a._load_symbol("gold", "GLD", START, force=False)
    assert calls == ["GLD"] and out is not None


# ── Phase 1.8: prices <= 0 become NaN before any ratio ──────────────────────

def test_drop_nonpositive_only_touches_prices():
    idx = pd.bdate_range("2020-04-15", periods=6)
    oil = pd.Series([20.0, 18.0, -37.6, 0.0, 10.0, 12.0], index=idx)
    out, bad = ma_mod._drop_nonpositive("oil", oil)
    assert list(bad) == [idx[2], idx[3]] and (out > 0).all() and len(out) == 4
    # Rates may legitimately be 0 (^IRX in March 2020) or negative: untouched.
    irx, bad = ma_mod._drop_nonpositive("yield_3m", oil)
    assert bad == [] and len(irx) == 6
    # Unknown / FRED series (real yields can be negative) are untouched too.
    ry, bad = ma_mod._drop_nonpositive("real_yield_10y", oil)
    assert bad == [] and len(ry) == 6


def test_negative_oil_does_not_flip_gold_oil(tmp_path, monkeypatch):
    def fake(symbol, start, retries=3):
        s = _synthetic_series(symbol)
        if symbol == "CL=F":
            s = s.copy()
            s.iloc[2000] = -37.0          # the 2020-04-20 artefact
        return s

    monkeypatch.setattr(ma_mod, "_download_symbol", fake)

    class _NoNet:
        def __init__(self, *a, **k):
            raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(ma_mod.yf, "Ticker", _NoNet)
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    bad_day = pd.bdate_range(START, periods=N_DAYS)[2000]
    assert a._nonpositive["oil"] == [bad_day]
    assert (a._prices["oil"] > 0).all()
    assert (a.get_indicators()["gold_oil"].dropna() > 0).all()    # no sign flip
    rep = a.data_quality_report(today=LAST_DAY + pd.offsets.BDay(1))
    assert rep.loc["oil", "n_nonpositive"] == 1 and rep.loc["gold", "n_nonpositive"] == 0


# ── Phase 1.9: probit must not invent a probability where the spread is missing ──

def test_probit_is_nan_where_spread_is_missing(tmp_path, monkeypatch):
    from scipy.stats import norm
    days = pd.bdate_range(START, periods=N_DAYS)
    gap = days[1800:1806]                      # 6 business days without ^IRX

    def fake(symbol, start, retries=3):
        s = _synthetic_series(symbol)
        return s.drop(gap) if symbol == "^IRX" else s

    monkeypatch.setattr(ma_mod, "_download_symbol", fake)

    class _NoNet:
        def __init__(self, *a, **k):
            raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(ma_mod.yf, "Ticker", _NoNet)
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    ind = a.get_indicators()

    # The old code gave Phi(-0.6045) = 27.3% on a spread of 0; that must not appear.
    fake_prob = round(float(norm.cdf(ma_mod.PROBIT_BETA0)) * 100, 2)
    assert fake_prob == pytest.approx(27.28, abs=0.01)
    limit = FFILL_LIMITS["daily"]
    after_fill = ind.loc[gap[limit:], "probit_recession_prob"]
    assert len(after_fill) == 6 - limit and after_fill.isna().all()
    assert not (ind["probit_recession_prob"] == fake_prob).any()
    sig = ind.loc[gap[limit:], "probit_signal"]
    assert sig.isna().all() and not (ind["probit_signal"] == "nan").any()

    # Elsewhere the formula is unchanged: Phi(beta0 + beta1 * spread) * 100.
    d = days[1000]
    expected = round(float(norm.cdf(ma_mod.PROBIT_BETA0 + ma_mod.PROBIT_BETA1 * ind.loc[d, "yield_curve"])) * 100, 2)
    assert ind.loc[d, "probit_recession_prob"] == pytest.approx(expected)

    # The snapshot reports "no value" as None, not NaN / "nan".
    snap = a.get_snapshot(gap[-1])
    assert snap.probit_recession_prob is None and snap.probit_signal is None
