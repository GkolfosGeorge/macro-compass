"""
7.2: snapshot schema v1, storage, previous-day comparison. Offline, synthetic data.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest

import macro_daily as md
from macro_analyzer import MacroAnalyzer, SYMBOLS
from test_no_lookahead import _Source, _run
from test_smoke import START, N_DAYS

DAYS = pd.bdate_range(START, periods=N_DAYS)
LAST = DAYS[-1]
RUN = LAST + pd.offsets.BDay(1)


class _Broken(_Source):
    """Synthetic source with oil missing and DXY stopped 10 days early."""

    def price(self, name):
        if name == "oil":
            return None
        s = super().price(name)
        return s.iloc[:-10] if name == "dxy" else s


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    ma = _run(mp, tmp_path_factory.mktemp("d"), _Source("synthetic"), None)
    mp.undo()
    return ma


def _doc(ma, **kw):
    return md.build_snapshot(ma, run_date=RUN, **kw)


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def test_schema_v1_shape_and_json_safe(loaded):
    doc = _doc(loaded)
    assert doc["schema_version"] == 1
    assert doc["as_of"] == LAST.strftime("%Y-%m-%d")
    assert set(doc) == {
        "schema_version", "as_of", "generated_at", "data_quality", "levels", "level_dates",
        "changes", "economy", "big_moves", "ratios", "probit_recession_12m_pct", "probit_category",
        "vix_mean_reversion", "model_view_unvalidated", "threshold_crossings_vs_prev_day"}
    assert set(doc["levels"]) == set(md.LEVELS) | {"eurusd", "gold_eur_oz"}
    assert set(doc["ratios"]) == {"copper_gold", "gold_silver", "gold_oil", "hyg_lqd"}
    assert doc["data_quality"]["status"] == "ok"
    json.dumps(doc, allow_nan=False)                      # no NaN / numpy types left


def test_no_allocation_or_sector_advice_anywhere(loaded):
    keys = set(_walk_keys(_doc(loaded)))
    assert not keys & {"asset_allocation", "favor_sectors", "avoid_sectors", "allocation"}


def test_levels_and_changes_match_raw_series(loaded):
    doc = _doc(loaded)
    gold = loaded._prices["gold_spot"]
    assert doc["levels"]["gold_usd_oz"] == pytest.approx(gold.iloc[-1], abs=1e-3)
    assert doc["changes"]["gold_usd_oz"]["unit"] == "pct"
    assert doc["changes"]["gold_usd_oz"]["d5"] == pytest.approx((gold.iloc[-1] / gold.iloc[-6] - 1) * 100, abs=0.01)
    y10 = loaded._prices["yield_10y"]
    assert doc["changes"]["ust_10y_pct"]["unit"] == "bp"
    assert doc["changes"]["ust_10y_pct"]["d1"] == pytest.approx((y10.iloc[-1] - y10.iloc[-2]) * 100, abs=0.06)
    prior = y10[y10.index.year < LAST.year].iloc[-1]
    assert doc["changes"]["ust_10y_pct"]["ytd"] == pytest.approx((y10.iloc[-1] - prior) * 100, abs=0.06)
    curve = doc["levels"]["curve_10y_3m_pp"]
    assert curve == pytest.approx(y10.iloc[-1] - loaded._prices["yield_3m"].iloc[-1], abs=1e-3)


def test_stale_or_missing_series_give_null_never_an_old_value(monkeypatch, tmp_path):
    ma = _run(monkeypatch, tmp_path, _Broken("synthetic"), None)
    doc = md.build_snapshot(ma, run_date=RUN)
    q = doc["data_quality"]
    assert q["status"] == "degraded" and q["missing"] == ["oil"] and q["stale"] == ["dxy"]
    for key in ("oil_wti_usd", "dxy"):
        assert doc["levels"][key] is None and doc["changes"][key] is None
    assert doc["ratios"]["gold_oil"] == {"value": None, "z": None, "pct": None}
    assert doc["levels"]["gold_usd_oz"] is not None
    json.dumps(doc, allow_nan=False)


def test_without_fred_key_is_flagged(monkeypatch, tmp_path):
    ma = _run(monkeypatch, tmp_path, _Source("synthetic"), None)
    ma.fred_api_key = None
    ma._prices = {k: v for k, v in ma._prices.items() if k in SYMBOLS}
    doc = md.build_snapshot(ma, run_date=RUN)
    assert doc["data_quality"]["fred"] == "no_api_key" and doc["data_quality"]["status"] == "degraded"
    assert doc["levels"]["ust_2y_pct"] is None and doc["levels"]["hy_oas_pct"] is None


def test_load_end_drops_the_partial_bar(monkeypatch, tmp_path):
    src = _Source("synthetic")
    monkeypatch.setattr(MacroAnalyzer, "_load_symbol",
                        lambda self, n, s, start, force: src.price(n))
    monkeypatch.setattr(MacroAnalyzer, "_fetch_spy_pe", staticmethod(lambda: None))
    ma = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START, end=DAYS[-2])
    assert ma.get_snapshot().date == DAYS[-2]
    assert max(s.index[-1] for s in ma._prices.values()) == DAYS[-2]


def _fake(as_of="2026-01-05", curve=0.10, vix=19.0, cat="low", raw="late_expansion"):
    return {"as_of": as_of, "levels": {"curve_10y_3m_pp": curve, "curve_10y_2y_pp": 0.5, "vix": vix},
            "probit_category": cat,
            "model_view_unvalidated": {"cycle_phase_raw": raw, "cycle_phase": "late_expansion",
                                       "risk_mode": "neutral", "inflation_env": "low"}}


def test_threshold_crossings():
    assert md.threshold_crossings(None, _fake()) == []
    assert md.threshold_crossings(_fake(), _fake()) == []
    out = md.threshold_crossings(_fake(), _fake(curve=-0.05, vix=36.0, cat="elevated",
                                               raw="early_contraction"))
    text = "\n".join(out)
    assert "10Y−3M" in text and "το 20" in text and "το 35" in text
    assert "low → elevated" in text and "late_expansion → early_contraction" in text
    assert len(out) == 5
    # A missing value is not a crossing.
    assert md.threshold_crossings(_fake(), _fake(curve=None, vix=None)) == []


def test_save_is_idempotent_and_previous_is_strictly_older(tmp_path):
    snaps, log = tmp_path / "snapshots", tmp_path / "logs" / "m.jsonl"
    for day in ("2026-01-05", "2026-01-06"):
        md.save_snapshot(_fake(day), snaps, log)
    again = copy.deepcopy(_fake("2026-01-06", vix=25.0))
    md.save_snapshot(again, snaps, log)                      # re-run of the same day
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [json.loads(l)["as_of"] for l in lines] == ["2026-01-05", "2026-01-06"]
    assert json.loads(lines[1])["levels"]["vix"] == 25.0
    assert (snaps / "2026-01-06.json").exists()
    assert md.previous_snapshot("2026-01-06", log)["as_of"] == "2026-01-05"
    assert md.previous_snapshot("2026-01-05", log) is None
    # A damaged line is skipped, and kept in the file.
    log.write_text(log.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")
    assert md.previous_snapshot("2026-01-07", log)["as_of"] == "2026-01-06"
    md.save_snapshot(_fake("2026-01-07"), snaps, log)
    assert "{broken" in log.read_text(encoding="utf-8")
