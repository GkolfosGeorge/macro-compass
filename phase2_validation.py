"""
Phase 2 validation. Implements docs/PHASE2_CRITERIA.md exactly as locked on 2026-12-18:
nothing here may be changed after seeing results; a correction is a new, dated section
in that file plus a re-run, never a quiet edit.

Needs the local real-price fixture (tests/fixtures/, never committed: Yahoo data):

    python phase2_validation.py            # writes docs/PHASE2_RESULTS.md

Only aggregates and episode dates are written, no price series. The report is
overwritten on every run; interpretation lives in docs/PHASE2_INTERPRETATION.md.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent / "tests"))
from test_no_lookahead import PRICES, _Source, _run          # noqa: E402  (fixture loader)
import macro_analyzer as ma_mod                              # noqa: E402

# ── constants locked in PHASE2_CRITERIA.md ──────────────────
DRAWDOWN = 0.15
HORIZON = 126                  # trading days
WARN_BEFORE, WARN_AFTER = 126, 21
TREND_DAYS = 210               # ~10 months
SHARE_TOLERANCE = 1.25
MIN_EVENTS_A, MIN_EPISODES_B = 5, 8
EPISODE_GAP_WEEKS = 13
AU_AG_Z, CU_AU_Z = 1.0, -0.5   # the analyzer's own thresholds (gs_z > 1.0, cg_z < -0.5)
SIGN_SHARE = 2 / 3
SUBPERIODS = {"έως 2012": (None, "2012-12-31"), "2013–2019": ("2013-01-01", "2019-12-31"),
              "από 2020": ("2020-01-01", None)}
MIN_PER_SUBPERIOD_B = 3
CONTRACTION = ("early_contraction", "late_contraction")


def load_model():
    mp = pytest.MonkeyPatch()
    try:
        return _run(mp, Path(tempfile.mkdtemp()), _Source("real"), None)
    finally:
        mp.undo()


def weekly_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each week."""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby(s.index.to_period("W-FRI")).max().values)


def drawdown_events(spy: pd.Series) -> list:
    """Declines of >= 15% from the running peak; an event ends when the peak is regained."""
    events, peak_v, peak_d, active = [], spy.iloc[0], spy.index[0], None
    for d, v in spy.items():
        if v >= peak_v:
            peak_v, peak_d, active = v, d, None
        elif active is None and v / peak_v - 1 <= -DRAWDOWN:
            active = {"peak": peak_d, "peak_value": float(peak_v), "trough": d, "depth": v / peak_v - 1}
            events.append(active)
        if active is not None and v / active["peak_value"] - 1 < active["depth"]:
            active["trough"], active["depth"] = d, float(v / active["peak_value"] - 1)
    return events


def subperiod_of(date: pd.Timestamp) -> str:
    for name, (lo, hi) in SUBPERIODS.items():
        if (lo is None or date >= pd.Timestamp(lo)) and (hi is None or date <= pd.Timestamp(hi)):
            return name
    raise ValueError(date)


# ── A ───────────────────────────────────────────────────────

def part_a(model_flag: pd.Series, probit_flag: pd.Series, trend_flag: pd.Series, spy: pd.Series, start) -> dict:
    flags = {"Μοντέλο (επιβεβαιωμένη φάση)": model_flag, "Μόνο probit": probit_flag, "Κανόνας τάσης": trend_flag}
    weeks = model_flag.index
    share = {k: float(v.mean()) for k, v in flags.items()}
    events = [e for e in drawdown_events(spy) if e["peak"] >= start]
    pos = {d: i for i, d in enumerate(spy.index)}
    for e in events:
        i = pos[e["peak"]]
        lo, hi = spy.index[max(0, i - WARN_BEFORE)], spy.index[min(len(spy) - 1, i + WARN_AFTER)]
        e["window_start"], e["window_end"] = lo, hi
        e["partial_window"] = lo < start
        inside = weeks[(weeks >= lo) & (weeks <= hi)]
        e["warned"] = {k: bool(v.reindex(inside).any()) for k, v in flags.items()}
        e["sub"] = subperiod_of(e["peak"])
    counts = {k: sum(e["warned"][k] for e in events) for k in flags}
    by_sub = {}
    for name in SUBPERIODS:
        evs = [e for e in events if e["sub"] == name]
        by_sub[name] = {"n": len(evs), **{k: sum(e["warned"][k] for e in evs) for k in flags}}
    m, t = "Μοντέλο (επιβεβαιωμένη φάση)", "Κανόνας τάσης"
    if len(events) < MIN_EVENTS_A:
        verdict = "ανεπαρκές (λιγότερα γεγονότα από το ελάχιστο)"
    else:
        total_ok = counts[m] >= counts[t] and share[m] <= SHARE_TOLERANCE * share[t]
        qualifying = [s for s, r in by_sub.items() if r["n"] >= 1]
        wins = [s for s in qualifying if by_sub[s][m] >= by_sub[s][t]]
        if not total_ok:
            verdict = "δεν επιβεβαιώθηκε"
        elif len(qualifying) < 2:
            verdict = "ανεπαρκές (σταθερότητα μη ελέγξιμη)"
        elif len(wins) < 2:
            verdict = "δεν επιβεβαιώθηκε (πετυχαίνει σε λιγότερες από 2 υποπεριόδους)"
        else:
            verdict = "επιβεβαιώθηκε"
    return {"events": events, "counts": counts, "share": share, "by_sub": by_sub, "verdict": verdict,
            "weeks": len(weeks), "flags": list(flags)}


# ── B ───────────────────────────────────────────────────────

def episodes(cond: pd.Series) -> list:
    c = cond.fillna(False).to_numpy(bool)
    return [cond.index[i] for i in range(EPISODE_GAP_WEEKS, len(c))
            if c[i] and not c[i - EPISODE_GAP_WEEKS:i].any()]


def forward_return(s: pd.Series, spy_index: pd.DatetimeIndex, d: pd.Timestamp):
    i = spy_index.get_indexer([d])[0]
    if i < 0 or i + HORIZON >= len(spy_index):
        return None
    a, b = s.asof(d), s.asof(spy_index[i + HORIZON])
    return None if pd.isna(a) or pd.isna(b) or a <= 0 else float(b / a - 1)


def summarise(rows: list, expected_sign: int) -> dict:
    """rows: dicts with date and value (relative return). expected_sign +1 / -1."""
    vals = np.array([r["value"] for r in rows])
    if len(vals) == 0:
        return {"n": 0}
    good = (vals * expected_sign) > 0
    return {"n": len(vals), "median": float(np.median(vals)), "mean": float(vals.mean()),
            "share_expected": float(good.mean()), "median_ok": bool(np.median(vals) * expected_sign > 0)}


def part_b(name, cond, outcome, expected_sign, spy_index, etf_outcome=None) -> dict:
    starts = episodes(cond)
    rows, incomplete = [], 0
    for d in starts:
        v = outcome(d)
        if v is None:
            incomplete += 1
        else:
            rows.append({"date": d, "value": v, "sub": subperiod_of(d)})
    total = summarise(rows, expected_sign)
    by_sub = {s: summarise([r for r in rows if r["sub"] == s], expected_sign) for s in SUBPERIODS}
    etf = None
    if etf_outcome is not None:
        erows = []
        for r in rows:
            v = etf_outcome(r["date"])
            if v is not None:
                erows.append({"date": r["date"], "value": v})
        etf = summarise(erows, expected_sign)
        etf["compared_with_futures"] = summarise(
            [r for r in rows if r["date"] in {e["date"] for e in erows}], expected_sign)
    if total["n"] < MIN_EPISODES_B:
        verdict = "ανεπαρκές (λιγότερα επεισόδια από το ελάχιστο)"
    elif not (total["median_ok"] and total["share_expected"] >= SIGN_SHARE):
        verdict = "δεν επιβεβαιώθηκε"
    else:
        qualifying = [s for s, r in by_sub.items() if r["n"] >= MIN_PER_SUBPERIOD_B]
        wins = [s for s in qualifying if by_sub[s]["median_ok"]]
        if len(qualifying) < 2:
            verdict = "ανεπαρκές (σταθερότητα μη ελέγξιμη)"
        elif len(wins) < 2:
            verdict = "δεν επιβεβαιώθηκε (πετυχαίνει σε λιγότερες από 2 υποπεριόδους)"
        elif etf and etf["n"] >= MIN_PER_SUBPERIOD_B and etf["compared_with_futures"]["median_ok"] != etf["median_ok"]:
            verdict = "ανεπαρκές (τα ETFs δίνουν άλλο πρόσημο από τα futures)"
        else:
            verdict = "επιβεβαιώθηκε"
    return {"name": name, "rows": rows, "incomplete": incomplete, "total": total,
            "by_sub": by_sub, "etf": etf, "verdict": verdict}


# ── report ──────────────────────────────────────────────────

def pct(x, d=1):
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"


def write_report(path, meta, a, bs, jumps):
    L = [f"# Φάση 2 — Αποτελέσματα (τρέχτηκε {meta['run']})", "",
         "Παράγεται από `phase2_validation.py` με τα κριτήρια του `PHASE2_CRITERIA.md` όπως κλειδώθηκαν. "
         "Όλα τα αποτελέσματα είναι **in-sample** (τα όρια ρυθμίστηκαν πάνω στο ίδιο ιστορικό).", "",
         f"Δεδομένα: ως {meta['last']}. Έναρξη δείγματος: {meta['start']} (πρώτη ημέρα με z-scores), "
         f"{a['weeks']} εβδομάδες.", "", "## Α. Προειδοποίηση πριν από πτώσεις ≥ 15%", "",
         "| Κανόνας | Γεγονότα που προειδοποίησε | % εβδομάδων σε προειδοποίηση |", "|---|---|---|"]
    n = len(a["events"])
    for k in a["flags"]:
        L.append(f"| {k} | {a['counts'][k]} από {n} | {pct(a['share'][k])} |")
    L += ["", f"**Αποτέλεσμα Α: {a['verdict']}**", "", "| Κορυφή | Πτώση | Βυθός | Μοντέλο | Probit | Τάση | Μερικό παράθυρο |",
          "|---|---|---|---|---|---|---|"]
    for e in a["events"]:
        w = e["warned"]
        yn = lambda b: "ναι" if b else "όχι"
        L.append(f"| {e['peak']:%Y-%m-%d} | {pct(e['depth'])} | {e['trough']:%Y-%m-%d} | "
                 f"{yn(w[a['flags'][0]])} | {yn(w[a['flags'][1]])} | {yn(w[a['flags'][2]])} | "
                 f"{'ναι' if e['partial_window'] else 'όχι'} |")
    L += ["", "Ανά υποπερίοδο (γεγονότα / προειδοποίησε μοντέλο / probit / τάση):", ""]
    for s, r in a["by_sub"].items():
        L.append(f"- {s}: {r['n']} / {r[a['flags'][0]]} / {r[a['flags'][1]]} / {r[a['flags'][2]]}")
    L += ["", "## Β. Ακραίοι λόγοι μετάλλων (επεισόδια, 126 συνεδριάσεις)", ""]
    for b in bs:
        t = b["total"]
        L += [f"### {b['name']}", ""]
        if t["n"]:
            L += [f"- Επεισόδια: {t['n']} (ανολοκλήρωτα, εκτός: {b['incomplete']}). Διάμεσος: {pct(t['median'])}, "
                  f"μέσος: {pct(t['mean'])}, ποσοστό με αναμενόμενο πρόσημο: {pct(t['share_expected'], 0)}."]
        else:
            L.append(f"- Κανένα ολοκληρωμένο επεισόδιο (ανολοκλήρωτα: {b['incomplete']}).")
        for s, r in b["by_sub"].items():
            if r["n"]:
                L.append(f"  - {s}: n={r['n']}, διάμεσος {pct(r['median'])}, αναμενόμενο πρόσημο {pct(r['share_expected'], 0)}")
        if b["etf"] and b["etf"]["n"]:
            e = b["etf"]
            L.append(f"- Έλεγχος με ETFs: n={e['n']}, διάμεσος {pct(e['median'])} "
                     f"(futures στα ίδια επεισόδια: {pct(e['compared_with_futures']['median'])}).")
        elif b["etf"] is not None:
            L.append("- Έλεγχος με ETFs: δεν υπάρχουν επεισόδια με πλήρη δεδομένα ETF.")
        L += [f"- **Αποτέλεσμα: {b['verdict']}**", ""]
        if b["rows"]:
            L.append("| Ημερομηνία | Σχετική απόδοση |\n|---|---|")
            L += [f"| {r['date']:%Y-%m-%d} | {pct(r['value'])} |" for r in b["rows"]]
            L.append("")
    if jumps:
        L += ["Επεισόδια με άλμα > 8σ στο παράθυρο: " + ", ".join(jumps), ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if not PRICES.exists():
        sys.exit("Missing local fixture: " + str(PRICES))
    ma = load_model()
    fx = pd.read_parquet(PRICES)
    h, ind = ma.get_history(), ma.get_indicators()
    spy = fx["spy"].dropna()

    start = max(ind["copper_gold_zscore"].first_valid_index(), ind["gold_silver_zscore"].first_valid_index(),
                h["cycle_phase"].first_valid_index(), spy.rolling(TREND_DAYS).mean().first_valid_index())
    wk = weekly_dates(h.index)
    wk = wk[wk >= start]
    phase = h["cycle_phase"].reindex(wk)
    probit = ind["probit_signal"].reindex(wk)
    sma = spy.rolling(TREND_DAYS).mean()
    model_flag = phase.isin(CONTRACTION)
    probit_flag = probit.isin(["high", "critical"])
    trend_flag = (spy.reindex(wk) < sma.reindex(wk))
    a = part_a(model_flag, probit_flag, trend_flag, spy, start)

    # ── B
    wz = pd.DataFrame({"cg": ind["copper_gold_zscore"].reindex(wk), "gs": ind["gold_silver_zscore"].reindex(wk)})
    gold, silver, copper = fx["gold_spot"].dropna(), fx["silver_spot"].dropna(), fx["copper"].dropna()
    idx = spy.index
    def rel(x, y):
        def f(d):
            rx, ry = forward_return(x, idx, d), forward_return(y, idx, d)
            return None if rx is None or ry is None else rx - ry
        return f

    mean126 = float((spy.shift(-HORIZON) / spy - 1)[spy.index >= start].dropna().mean())

    def spy_vs_mean(d):
        r = forward_return(spy, idx, d)
        return None if r is None else r - mean126

    etf = {k: ma_mod._download_symbol(sym, "2000-01-01") for k, sym in (("cper", "CPER"),)}
    gld, slv = fx["gold"].dropna(), fx["silver"].dropna()

    def etf_rel(x, y):
        def f(d):
            if x is None or y is None or d < max(x.index[0], y.index[0]):
                return None
            return rel(x, y)(d)
        return f

    bs = [part_b("Β1: Au/Ag z > 1,0 → ασήμι έναντι χρυσού", wz["gs"] > AU_AG_Z, rel(silver, gold), +1, idx,
                 etf_rel(slv, gld)),
          part_b("Β2: Cu/Au z < −0,5 → χαλκός έναντι χρυσού", wz["cg"] < CU_AU_Z, rel(copper, gold), +1, idx,
                 etf_rel(etf["cper"], gld)),
          part_b("Β3: Cu/Au z < −0,5 → SPY κάτω από τον μέσο 126ήμερο", wz["cg"] < CU_AU_Z, spy_vs_mean, -1, idx)]

    jump_dates = ma.data_quality_report()["jump_dates"]
    jumps = []
    for b in bs[:2]:
        for r in b["rows"]:
            end = idx[idx.get_indexer([r["date"]])[0] + HORIZON]
            legs = ("silver_spot", "gold_spot") if b["name"].startswith("Β1") else ("copper", "gold_spot")
            hit = [n for n in legs if n in jump_dates.index
                   and any(r["date"] <= d <= end for d in jump_dates[n])]
            if hit:
                jumps.append(f"{b['name'][:2]} {r['date']:%Y-%m-%d} ({', '.join(hit)})")
    meta = {"run": pd.Timestamp.today().strftime("%Y-%m-%d"), "last": f"{spy.index[-1]:%Y-%m-%d}",
            "start": f"{start:%Y-%m-%d}"}
    out = Path(__file__).parent / "docs" / "PHASE2_RESULTS.md"
    write_report(out, meta, a, bs, jumps)
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
