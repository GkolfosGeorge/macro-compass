"""
Phase 1.5: causal phase hysteresis replaces the retroactive smoothing.
Pure-function table tests + history/snapshot agreement on synthetic data.
"""

import numpy as np
import pandas as pd
import pytest

from macro_analyzer import MacroAnalyzer, PHASE_CONFIRM_WEEKS, _apply_phase_hysteresis
from test_smoke import START, offline  # noqa: F401  (offline is a fixture)

H = _apply_phase_hysteresis


def _conf(raw, n):
    return "".join(H(list(raw), n)[0])


def test_default_is_eight_weeks():
    assert PHASE_CONFIRM_WEEKS == 8


@pytest.mark.parametrize("raw,n,expected", [
    # A switch is confirmed on the n-th consecutive week of the new phase.
    ("AAABBB",   3, "AAAAAB"),
    ("AAABBBB",  2, "AAAABBB"),
    # n = 1: no delay at all.
    ("AABBA",    1, "AABBA"),
    # A short excursion (shorter than n) never changes the confirmed phase.
    ("AAABBAAA", 3, "AAAAAAAA"),
    # An interrupted candidate restarts its count: B B A B B never reaches 3 in a row.
    ("AAABBABB", 3, "AAAAAAAA"),
    # Candidate changes to another phase: the count restarts with the new candidate.
    ("AABBCCCC", 3, "AAAAAACC"),
    # After confirming, the new phase is the reference and A has to earn its way back.
    ("AABBBAAA", 3, "AAAABBBA"),
])
def test_hysteresis_table(raw, n, expected):
    assert _conf(raw, n) == expected


def test_pending_flag_and_week_counter():
    conf, pend, wks = H(list("AABBBBA"), 3)
    assert conf == list("AAAABBB")
    assert pend == [False, False, True, True, False, False, True]
    assert wks == [0, 0, 1, 2, 0, 0, 1]


def test_is_causal_extending_the_input_never_changes_the_past():
    rng = np.random.default_rng(7)
    raw = list(rng.choice(list("ABCD"), size=300, p=[0.55, 0.15, 0.15, 0.15]))
    full = H(raw, 8)
    for cut in (10, 57, 123, 299):
        part = H(raw[:cut], 8)
        for f, p in zip(full, part):
            assert f[:cut] == p


def test_snapshot_and_history_use_the_same_confirmation(offline, tmp_path):  # noqa: F811
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    hist = a.get_history()
    assert {"cycle_phase", "cycle_phase_raw", "phase_change_pending", "weeks_in_candidate"} <= set(hist.columns)

    # For the last trading day of a week F, the weekly point is labelled by the Sunday
    # after it, and get_history() shows it from the next Monday. The snapshot at F must
    # agree with that history row on every phase field.
    checked = 0
    idx = a.get_indicators().index
    for F in idx[(idx.dayofweek == 4)][100:-5:37]:
        mon = F + pd.Timedelta(days=3)
        if mon not in hist.index:
            continue
        snap, row = a.get_snapshot(F), hist.loc[mon]
        assert snap.cycle_phase == row["cycle_phase"]
        assert snap.cycle_phase_raw == row["cycle_phase_raw"]
        assert snap.phase_change_pending == bool(row["phase_change_pending"])
        assert snap.weeks_in_candidate == int(row["weeks_in_candidate"])
        checked += 1
    assert checked >= 5


def test_snapshot_fields_are_consistent(offline, tmp_path):  # noqa: F811
    a = MacroAnalyzer(cache_folder=str(tmp_path)).load(start=START)
    s = a.get_snapshot()
    assert s.cycle_phase_raw is not None
    if s.phase_change_pending:
        assert s.cycle_phase != s.cycle_phase_raw and s.weeks_in_candidate >= 1
    else:
        assert s.weeks_in_candidate == 0
