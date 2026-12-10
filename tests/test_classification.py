"""
Characterization tests: they LOCK the current classification behaviour.

They do not claim the logic is right (the classification is unvalidated, see
CLAUDE.md §1). They exist so that any future change to a threshold or branch
shows up as a failing row here and has to be a deliberate, reviewed decision.
Expected values were derived by reading the code, then confirmed by running it.
"""

import numpy as np
import pandas as pd
import pytest

from macro_analyzer import (
    MacroAnalyzer,
    _determine_cycle_phase,
    _determine_inflation_env,
)

NAN = np.nan


# ── _determine_cycle_phase ───────────────────────────────────
# columns: curve, cg_z, credit_z, vix, spy_above_200, gold_roc, real_yield_pressure

PHASE_CASES = [
    # id,                     curve, cg_z, cr_z,  vix,   above, g_roc, ryp,  expected
    ("credit_crisis",          0.5,   0.0, -0.8,  30.0,  0,     0.0,  None, "late_contraction"),
    ("macro_crisis",           0.5,  -0.5,  0.0,  25.0,  0,     0.0,  None, "late_contraction"),
    ("rate_crisis",            0.5,   0.0,  0.0,  25.0,  0,     0.0,  0.05, "late_contraction"),
    ("ryp_exactly_0.02_is_not_crisis",
                               1.0,   0.0,  0.0,  25.0,  0,     0.0,  0.02, "late_expansion"),
    ("vix_exactly_20_not_high",
                               0.5,   0.0, -0.8,  20.0,  0,     0.0,  None, "late_expansion"),
    ("vix_just_above_20_is_high",
                               0.5,   0.0, -0.8,  20.01, 0,     0.0,  None, "late_contraction"),
    ("growth_down_early_contr",
                               1.0,  -0.5,  0.0,  18.0,  0,     0.0,  None, "early_contraction"),
    ("inverted_curve",        -0.5,   0.0,  0.0,  18.0,  1,     0.0,  None, "early_contraction"),
    ("inverted_but_calm_bull",
                              -0.5,   0.0,  0.0,  12.0,  1,     0.0,  None, "late_expansion"),
    ("steep_and_growth_up",    2.0,   1.0,  0.0,  18.0,  1,     0.0,  None, "early_expansion"),
    ("flat_neutral",           1.0,   0.0,  0.0,  18.0,  1,     0.0,  None, "late_expansion"),
    ("below_sma_calm_default", 1.0,   0.0,  0.0,  18.0,  0,     0.0,  None, "late_expansion"),
    ("credit_bad_falls_to_default",
                               1.0,   0.0, -0.8,  18.0,  1,     0.0,  None, "late_expansion"),
    ("all_nan_uses_defaults",  NAN,   NAN,  NAN,  NAN,   NAN,   NAN,  NAN,  "late_expansion"),
]


@pytest.mark.parametrize(
    "curve,cg_z,cr_z,vix,above,g_roc,ryp,expected",
    [c[1:] for c in PHASE_CASES],
    ids=[c[0] for c in PHASE_CASES],
)
def test_cycle_phase_table(curve, cg_z, cr_z, vix, above, g_roc, ryp, expected):
    got = _determine_cycle_phase(
        yield_curve=curve,
        copper_gold_z=cg_z,
        credit_z=cr_z,
        vix=vix,
        spy_above_200=above,
        gold_roc=g_roc,
        real_yield_pressure=ryp,
    )
    assert got == expected


# ── _determine_inflation_env ─────────────────────────────────
# columns: g_roc, go_z, t_roc, y_roc, g_pct, cg_z

INFL_CASES = [
    ("stagflation",           0.0,  0.5, 0.0,  0.0,   90.0, -0.6, "stagflation"),
    ("stag_excluded_yields_dropping",
                              0.0,  0.5, 0.0, -0.10,  90.0, -0.6, "low"),
    ("falling",               0.0,  2.5, 0.0, -0.01,  50.0,  0.0, "falling"),
    ("high",                  0.10, 0.0, 0.01, 0.02,  50.0,  0.0, "high"),
    ("rising_path_a",         0.06, 0.5, 0.0,  0.01,  50.0,  0.0, "rising"),
    ("rising_path_b",         0.0, -0.5, 0.0,  0.07,  50.0,  0.0, "rising"),
    ("low",                  -0.01, 0.0, 0.0, -0.01,  50.0,  0.0, "low"),
    ("fallthrough_rising",    0.01, 0.5, 0.0,  0.01,  50.0,  0.0, "rising"),
    ("fallthrough_low",       0.01, 0.5, 0.0, -0.01,  50.0,  0.0, "low"),
    ("all_none_defaults",     None, None, None, None, None, None, "low"),
]


@pytest.mark.parametrize(
    "g_roc,go_z,t_roc,y_roc,g_pct,cg_z,expected",
    [c[1:] for c in INFL_CASES],
    ids=[c[0] for c in INFL_CASES],
)
def test_inflation_env_table(g_roc, go_z, t_roc, y_roc, g_pct, cg_z, expected):
    got = _determine_inflation_env(
        gold_roc=g_roc,
        gold_oil_z=go_z,
        tips_roc=t_roc,
        yield_10y_roc=y_roc,
        gold_pct=g_pct,
        copper_gold_z=cg_z,
    )
    assert got == expected


# ── _classify_row ────────────────────────────────────────────

@pytest.fixture
def analyzer():
    return MacroAnalyzer()  # constructor does no I/O


def test_classify_row_all_bullish(analyzer):
    row = pd.Series({
        "copper_gold_zscore": 1.0,        # +2 bull
        "yield_curve": 2.0,               # steep: +1 bull
        "yield_inverted": 0,
        "credit_spread_zscore": 1.0,      # +1 bull
        "vix": 15.0,                      # +1 bull
        "gold_silver_zscore": -1.0,       # +1 bull
        "gold_oil_zscore": 0.0,           # bullish label, no score
        "dxy_roc_20": 0.0,
        "real_yield_pressure": -0.05,     # +1 bull
        "spy_above_sma200": 1,
        "spy_roc_60": 0.05,               # +1 bull
        "eyg": 0.02,                      # ignored since Phase 1.4 (not in the score)
    })
    r = analyzer._classify_row(row)
    assert (r["bull_score"], r["bear_score"]) == (8, 0)
    assert r["risk_mode"] == "risk_on"
    assert r["macro_score"] == 10.0       # 8 / max_possible(8) * 10
    assert r["cycle_phase"] == "early_expansion"
    assert r["inflation_env"] == "low"    # no momentum inputs -> defaults
    assert r["dollar_trend"] == "neutral"
    assert r["signals"]["copper_gold"].direction == "bullish"
    assert r["signals"]["yield_curve"].direction == "bullish"


def test_classify_row_all_bearish(analyzer):
    row = pd.Series({
        "copper_gold_zscore": -1.0,       # +2 bear
        "yield_curve": -0.5,              # inverted: +2 bear
        "yield_inverted": 1,
        "credit_spread_zscore": -1.0,     # +2 bear
        "vix": 40.0,                      # > 35: +2 bear
        "gold_silver_zscore": 1.5,        # +1 bear
        "gold_oil_zscore": 2.0,           # +1 bear
        "real_yield_pressure": 0.05,      # +1 bear
        "spy_above_sma200": 0,            # +1 bear
        "eyg": -0.01,                     # ignored since Phase 1.4 (was +2 bear)
    })
    r = analyzer._classify_row(row)
    assert (r["bull_score"], r["bear_score"]) == (0, 12)
    assert r["risk_mode"] == "risk_off"
    assert r["macro_score"] == 0.0
    assert r["cycle_phase"] == "late_contraction"
    assert r["signals"]["yield_curve"].direction == "bearish"
    assert r["signals"]["vix"].direction == "bearish"


def test_classify_row_empty_row_is_neutral(analyzer):
    r = analyzer._classify_row(pd.Series(dtype=float))
    assert (r["bull_score"], r["bear_score"]) == (0, 0)
    assert r["risk_mode"] == "neutral"
    assert r["macro_score"] == 0.0
    assert r["cycle_phase"] == "late_expansion"   # the documented default
    assert r["signals"] == {}


def test_classify_row_risk_mode_boundary_is_65_percent(analyzer):
    # bull = copper_gold(+2) + vix(+1) + gold_silver(+1) = 4
    # bear = credit(+2) = 2   -> bull share 4/6 = 66.7% >= 65%  -> risk_on
    row = pd.Series({
        "copper_gold_zscore": 1.0, "vix": 15.0, "gold_silver_zscore": -1.0,
        "credit_spread_zscore": -1.0,
    })
    assert analyzer._classify_row(row)["risk_mode"] == "risk_on"
    # Add one bear point (gold/oil > 1.5): bull 4, bear 3 -> 57% -> neutral
    row["gold_oil_zscore"] = 2.0
    assert analyzer._classify_row(row)["risk_mode"] == "neutral"
