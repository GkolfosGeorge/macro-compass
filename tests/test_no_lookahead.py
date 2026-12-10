"""
Phase 1.10 -- the most important test of Phase 1.

For ~10 random historical dates t: cut every primary series at t, run the whole
pipeline, and require that what the model says at t (indicators row + snapshot)
is identical to what the FULL-history run says about t. If a number at t changes
when the future is removed, that number used the future.

Two data sources:
  * synthetic series (always runs, offline, committed);
  * a local fixture of real prices in tests/fixtures/ (never committed: Yahoo data).
    Skipped when the fixture is not there.
"""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import macro_analyzer as ma_mod
from macro_analyzer import MacroAnalyzer, SYMBOLS
from test_smoke import START, N_DAYS, _synthetic_series

FIXTURES = Path(__file__).parent / "fixtures"
PRICES   = FIXTURES / "prices_2026-12-09.parquet"
N_DATES  = 10
SEED     = 20261210


def _synthetic_fred(name: str) -> pd.Series:
    rng = np.random.default_rng(sum(map(ord, name)))
    idx = pd.bdate_range(START, periods=N_DAYS)
    base = {"real_yield_10y": 1.0, "yield_2y": 2.5, "tbill_3m_fred": 2.0,
            "sofr": 1.5, "hy_oas": 4.0}[name]
    s = pd.Series(base + np.cumsum(rng.normal(0, 0.02, N_DAYS)), index=idx, name=name)
    return s.iloc[300:] if name == "hy_oas" else s       # short history, like the real one


class _Source:
    """Provides raw series by internal name, optionally truncated at `cut`."""

    def __init__(self, kind: str):
        self.kind = kind
        if kind == "real":
            self.fx = pd.read_parquet(PRICES)

    def price(self, name):
        if self.kind == "real":
            return self.fx[name].dropna() if name in self.fx else None
        return _synthetic_series(SYMBOLS[name])

    def fred(self, name):
        if self.kind == "real":
            p = FIXTURES / f"fred_{name}.parquet"
            if not p.exists():
                return None
            return pd.read_parquet(p).squeeze()
        return _synthetic_fred(name)


def _run(monkeypatch, tmp_path, src: _Source, cut):
    def trunc(s):
        return None if s is None else (s if cut is None else s[s.index <= cut])

    monkeypatch.setattr(MacroAnalyzer, "_load_symbol",
                        lambda self, name, symbol, start, force: trunc(src.price(name)))
    monkeypatch.setattr(MacroAnalyzer, "_fetch_fred",
                        lambda self, sid, name, start, force=False: trunc(src.fred(name)))
    monkeypatch.setattr(MacroAnalyzer, "_fetch_spy_pe", staticmethod(lambda: None))
    return MacroAnalyzer(cache_folder=str(tmp_path), fred_api_key="dummy").load(start="2000-01-01")


def _same(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        try:
            return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-9, equal_nan=True))
        except (TypeError, ValueError):
            return False
    if a is None or b is None:
        return (a is None or pd.isna(a)) and (b is None or pd.isna(b))
    try:
        if pd.isna(a) and pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass
    return a == b


SKIP_SNAPSHOT_FIELDS = {"signals", "favor_sectors", "avoid_sectors", "asset_allocation"}


def _check(monkeypatch, tmp_path, kind: str, warmup: int):
    src = _Source(kind)
    full = _run(monkeypatch, tmp_path / "full", src, None)
    ind_full = full.get_indicators()

    rng = np.random.default_rng(SEED)
    candidates = ind_full.index[warmup:-1]
    # 4 calendar edge cases (where monthly resampling / weekly "last" could leak) + random dates
    ix = pd.Series(candidates, index=candidates)
    me = ix.groupby([ix.index.year, ix.index.month]).last()
    ms = ix.groupby([ix.index.year, ix.index.month]).first()
    month_end, month_start = me.iloc[len(me) // 2], ms.iloc[len(ms) // 3]
    fridays     = candidates[candidates.dayofweek == 4]
    friday      = fridays[len(fridays) // 10]
    mondays     = candidates[candidates.dayofweek == 0]
    monday      = mondays[len(mondays) // 3]
    edges = {month_end, month_start, friday, monday}
    rest  = [d for d in candidates if d not in edges]
    random_dates = rng.choice(rest, size=N_DATES - len(edges), replace=False)
    dates = sorted(set(edges) | set(map(pd.Timestamp, random_dates)))

    problems = []
    for t in map(pd.Timestamp, dates):
        cut = _run(monkeypatch, tmp_path / f"cut_{t.date()}", src, t)
        ind_cut = cut.get_indicators()
        if ind_cut.index[-1] != t:
            problems.append(f"{t.date()}: truncated run ends at {ind_cut.index[-1].date()}")
            continue

        # 1) every indicator column at t
        row_c, row_f = ind_cut.iloc[-1], ind_full.loc[t]
        for col in ind_cut.columns:
            if col in ind_full.columns and not _same(row_c[col], row_f[col]):
                problems.append(f"{t.date()} indicator {col}: cut={row_c[col]!r} full={row_f[col]!r}")

        # 2) the snapshot at t (phase, score, probit, z-scores ... everything scalar)
        s_c, s_f = cut.get_snapshot(), full.get_snapshot(t)
        for f in fields(s_c):
            if f.name in SKIP_SNAPSHOT_FIELDS:
                continue
            a, b = getattr(s_c, f.name), getattr(s_f, f.name)
            if not _same(a, b):
                problems.append(f"{t.date()} snapshot {f.name}: cut={a!r} full={b!r}")

        # 3) the history row for the last COMPLETED week must not change either
        h_c, h_f = cut.get_history(), full.get_history()
        h_t = h_c.index[-1]
        for col in ("cycle_phase", "cycle_phase_raw", "macro_score", "risk_mode", "inflation_env"):
            if not _same(h_c.loc[h_t, col], h_f.loc[h_t, col]):
                problems.append(f"{t.date()} history[{h_t.date()}] {col}: "
                                f"cut={h_c.loc[h_t, col]!r} full={h_f.loc[h_t, col]!r}")
    return problems


def _report(problems):
    # Summarise: which fields fail, on how many dates.
    from collections import Counter
    kinds = Counter(p.split(": ")[0].split(" ", 1)[1] for p in problems)
    return "\n".join([f"{n}x {k}" for k, n in kinds.most_common()] + [""] + problems[:12])


def test_no_lookahead_synthetic(monkeypatch, tmp_path):
    problems = _check(monkeypatch, tmp_path, "synthetic", warmup=1400)
    assert not problems, "lookahead detected:\n" + _report(problems)


@pytest.mark.skipif(not PRICES.exists(), reason="local real-price fixture not present")
def test_no_lookahead_real_prices(monkeypatch, tmp_path):
    problems = _check(monkeypatch, tmp_path, "real", warmup=1500)
    assert not problems, "lookahead detected:\n" + _report(problems)
