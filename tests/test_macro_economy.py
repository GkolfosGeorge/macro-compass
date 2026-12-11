"""
Informational series, EUR conversion and big moves. Offline.
"""

import numpy as np
import pandas as pd
import pytest

import macro_daily as md
import macro_economy as me
import macro_mail as mm
from test_macro_daily import LAST, RUN, loaded  # noqa: F401  (fixture)

TODAY = pd.Timestamp("2026-12-11")


def _fred(series_id, start):
    if series_id in ("DFEDTARU", "DFEDTARL"):
        idx = pd.date_range("2026-01-01", "2026-12-10")
        base = 4.25 if series_id == "DFEDTARU" else 4.00
        return pd.Series(np.where(idx < "2026-12-10", base - 0.25, base), index=idx)
    if series_id in ("CPIAUCSL", "PCEPILFE", "UNRATE"):
        idx = pd.date_range("2024-01-01", "2026-11-01", freq="MS")
        return pd.Series(100 * 1.002 ** np.arange(len(idx)), index=idx)
    if series_id == "ICSA":
        idx = pd.date_range("2026-01-03", "2026-12-05", freq="W-SAT")
        return pd.Series(np.arange(len(idx)) * 1000.0 + 180000, index=idx)
    return pd.Series(2.3, index=pd.bdate_range("2026-11-01", "2026-12-10"))


def test_economy_values_and_transforms():
    entries, problems = me.fetch_economy("k", TODAY, fetch=_fred)
    assert problems == []
    assert entries["fed_funds_upper_pct"] == {"value": 4.25, "previous": 4.0, "date": "2026-12-10"}
    assert entries["cpi_yoy_pct"]["value"] == pytest.approx((1.002 ** 12 - 1) * 100, abs=0.01)
    assert entries["cpi_yoy_pct"]["date"] == "2026-11-01"
    assert entries["initial_claims_k"]["value"] - entries["initial_claims_k"]["previous"] == 1


def test_yoy_never_compares_with_the_wrong_month():
    def gap(series_id, start):
        s = _fred(series_id, start)
        return s.drop(pd.Timestamp("2025-11-01")) if series_id == "CPIAUCSL" else s

    entries, problems = me.fetch_economy("k", TODAY, fetch=gap)
    assert entries["cpi_yoy_pct"] is None and any("CPIAUCSL" in p for p in problems)


def test_economy_failures_are_named_without_leaking_messages():
    def bad(series_id, start):
        if series_id == "UNRATE":
            raise OSError("https://example.invalid/?api_key=SECRET")
        s = _fred(series_id, start)
        return s[:"2026-06-01"] if series_id == "T10YIE" else s

    entries, problems = me.fetch_economy("k", TODAY, fetch=bad)
    assert entries["unemployment_pct"] is None and "UNRATE: OSError" in problems
    assert "SECRET" not in " ".join(problems)
    assert me.fetch_economy(None, TODAY) == ({k: None for k in me.SERIES}, [])


def test_eurusd_cut_stale_and_missing():
    idx = pd.date_range("2026-11-01", "2026-12-11")          # includes weekends and today
    s, problems = me.fetch_eurusd(TODAY, download=lambda *a: pd.Series(1.1, index=idx))
    assert problems == [] and s.index[-1] == pd.Timestamp("2026-12-10") and (s.index.dayofweek < 5).all()
    s, problems = me.fetch_eurusd(TODAY, download=lambda *a: pd.Series(1.1, index=idx[:10]))
    assert s is None and "παλιά" in problems[0]
    assert me.fetch_eurusd(TODAY, download=lambda *a: None) == (None, ["EURUSD: λείπει"])


def test_snapshot_converts_gold_and_flags_extra_problems(loaded):  # noqa: F811
    gold = loaded._prices["gold_spot"]
    fx = pd.Series(1.25, index=gold.index)
    doc = md.build_snapshot(loaded, run_date=RUN, eurusd=(fx, []))
    assert doc["levels"]["eurusd"] == 1.25
    assert doc["levels"]["gold_eur_oz"] == pytest.approx(gold.iloc[-1] / 1.25, abs=1e-3)
    assert doc["level_dates"]["gold_eur_oz"] == LAST.strftime("%Y-%m-%d")
    bad = md.build_snapshot(loaded, run_date=RUN, eurusd=(None, ["EURUSD: λείπει"]))
    assert bad["levels"]["gold_eur_oz"] is None and bad["data_quality"]["status"] == "degraded"
    text = mm.render_text(bad)
    assert "EURUSD: λείπει" in text and "Χρυσός (€/oz)" in text


def test_big_move_uses_only_the_changes_before_it():
    idx = pd.bdate_range("2025-01-01", periods=300)
    rng = np.random.default_rng(1)
    s = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)), index=idx)
    s.iloc[-1] = s.iloc[-2] * 1.10
    move = md._big_move("vix", s, "pct")
    assert move["d1"] == pytest.approx(10, abs=0.01) and move["sigmas"] > 8
    s.iloc[-1] = s.iloc[-2] * 1.001
    assert md._big_move("vix", s, "pct") is None
    assert md._big_move("vix", s.iloc[-50:], "pct") is None          # too little history


def test_mail_shows_economy_and_big_moves():
    from test_macro_mail import _doc
    doc = _doc()
    doc["economy"], _ = me.fetch_economy("k", TODAY, fetch=_fred)
    doc["big_moves"] = [{"key": "vix", "d1": 26.5, "unit": "pct", "sigmas": 3.4, "date": "2026-12-10"},
                        {"key": "ust_10y_pct", "d1": -14.0, "unit": "bp", "sigmas": 2.4, "date": "2026-12-10"}]
    text = mm.render_text(doc)
    assert "• VIX: +26.5% (3.4σ, 10/12)" in text and "• Απόδοση 10Y: -14 bp (2.4σ, 10/12)" in text
    assert "4.00–4.25%" in text and "3.75–4.00%" in text and "11/2026" in text
    assert "Καμία κίνηση πάνω από 2σ." in mm.render_text(_doc())
