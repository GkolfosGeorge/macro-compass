"""
Daily macro snapshot and mail.

    python macro_daily.py

Environment:
    FRED_API_KEY              optional; without it the FRED figures are missing
    GMAIL_USER, GMAIL_APP_PASSWORD, ALERT_RECIPIENT   see macro_send.py
    ALERT_DRY_RUN=1           print the mail; send nothing, store no history
    MACRO_DATA_DIR            where snapshots/ and logs/ are written (default: here)
    MACRO_SENT_MARKER         file created once a mail has left (used by the workflow)

Builds a versioned JSON document from MacroAnalyzer, stores it
(snapshots/YYYY-MM-DD.json and one line in logs/macro_snapshots.jsonl) and
compares it with the previous day's. The mail and the commentary are built on
top of this document.

SNAPSHOT SCHEMA v1  (change SCHEMA_VERSION when a field changes meaning)
-----------------------------------------------------------------------
as_of            date of the data (latest completed trading day), not of the run
generated_at     UTC time of the run
data_quality     status "ok" | "degraded"; stale / missing series names;
                 jumps: >8 sigma daily moves in the last few days (futures rolls)
levels           units are in the key name: _usd_oz, _usd_lb, _usd, _pct (percent),
                 _pp (percentage points); dxy / vix / spy / qqq / iwm are index
                 levels or ETF prices. null = series stale or missing (never an old value)
level_dates      date of the observation behind each level (FRED lags 1-2 days)
changes          per level: d1, d5, m1 (21 observations), ytd, and "unit":
                 "bp" (basis points, for yields and spreads) or "pct" (percent)
ratios           value, z (rolling z-score), pct (rolling percentile 0-100)
probit_*         Estrella & Mishkin approximation, percent, and its category
vix_mean_reversion  long-term mean, z, half-life (days), bands, signal
model_view_unvalidated  cycle phase, risk mode, inflation env, score, signals.
                 NOT validated; thresholds were not calibrated out of sample
economy          US figures from FRED (macro_economy.py): value, previous, date of the
                 period. Informational; not used by the model
big_moves        levels whose last daily change exceeds BIG_MOVE_SIGMAS standard
                 deviations of the previous year's daily changes
threshold_crossings_vs_prev_day  what changed since the previous stored snapshot
run_date, no_new_data  day of the run; true if this as_of was already stored by an
                 earlier day's run (weekend, holiday). Such runs are not stored
claude           headline, tone, key_drivers, news_sources, prompt_version, or error

Deliberately absent: asset allocation and sector rotation (textbook, unvalidated).
ytd is measured from the last observation of the previous calendar year.
"""

import json
import math
import os
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import macro_claude
import macro_economy
import macro_mail
import macro_send
from macro_analyzer import MacroAnalyzer, VIX_HIGH, VIX_STRESS, _expected_last_bday

SCHEMA_VERSION = 1

SNAPSHOT_DIR = Path("snapshots")
LOG_PATH     = Path("logs") / "macro_snapshots.jsonl"

# level key -> (series name(s) in MacroAnalyzer, unit of its changes)
# Two names mean "first minus second" (a curve), in percentage points.
LEVELS = {
    "gold_usd_oz":      (("gold_spot",),               "pct"),
    "silver_usd_oz":    (("silver_spot",),             "pct"),
    "platinum_usd_oz":  (("platinum",),                "pct"),
    "copper_usd_lb":    (("copper",),                  "pct"),
    "oil_wti_usd":      (("oil",),                     "pct"),
    "ust_3m_pct":       (("yield_3m",),                "bp"),
    "ust_2y_pct":       (("yield_2y",),                "bp"),
    "ust_10y_pct":      (("yield_10y",),               "bp"),
    "ust_30y_pct":      (("yield_30y",),               "bp"),
    "real_10y_pct":     (("real_yield_10y",),          "bp"),
    "curve_10y_3m_pp":  (("yield_10y", "yield_3m"),    "bp"),
    "curve_10y_2y_pp":  (("yield_10y", "yield_2y"),    "bp"),
    "hy_oas_pct":       (("hy_oas",),                  "bp"),
    "dxy":              (("dxy",),                     "pct"),
    "vix":              (("vix",),                     "pct"),
    "spy":              (("spy",),                     "pct"),
    "qqq":              (("qqq",),                     "pct"),
    "iwm":              (("iwm",),                     "pct"),
}

# ratio key -> (indicator value column, z column, percentile column, input series)
RATIOS = {
    "copper_gold": ("copper_gold", "copper_gold_zscore", "copper_gold_pct", ("copper", "gold_spot")),
    "gold_silver": ("gold_silver", "gold_silver_zscore", "gold_silver_pct", ("gold_spot", "silver_spot")),
    "gold_oil":    ("gold_oil", "gold_oil_zscore", "gold_oil_pct", ("gold_spot", "oil")),
    "hyg_lqd":     ("credit_spread_ratio", "credit_spread_zscore", "credit_spread_pct", ("hyg", "lqd")),
}

JUMP_RECENT_BDAYS = 5

# "Big move" is a presentation filter for the mail, not a model threshold.
BIG_MOVE_SIGMAS = 2.0
BIG_MOVE_WINDOW = 252
BIG_MOVE_SKIP = ("iwm",)           # logged, not mailed


# ── helpers ─────────────────────────────────────────────────

def _num(x, digits: int = 4) -> Optional[float]:
    """JSON-safe number: None for missing / NaN / inf."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _txt(x) -> Optional[str]:
    return x if isinstance(x, str) and x != "nan" else None


def _day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _level_series(ma: MacroAnalyzer, names: tuple, usable: set) -> Optional[pd.Series]:
    """Raw (unfilled) series behind a level; None if any input is stale or missing."""
    if any(n not in usable for n in names):
        return None
    s = ma._prices[names[0]].dropna()
    if len(names) == 2:
        a, b = s.align(ma._prices[names[1]].dropna(), join="inner")   # same-date difference
        s = a - b
    return s if not s.empty else None


def _changes(s: pd.Series, unit: str) -> dict:
    last = float(s.iloc[-1])

    def change(base) -> Optional[float]:
        if base is None:
            return None
        if unit == "bp":
            return _num((last - base) * 100, 1)
        return _num((last / base - 1) * 100, 2) if base != 0 else None

    def back(n):
        return float(s.iloc[-1 - n]) if len(s) > n else None

    prior_year = s[s.index.year < s.index[-1].year]
    return {
        "d1": change(back(1)),
        "d5": change(back(5)),
        "m1": change(back(21)),
        "ytd": change(float(prior_year.iloc[-1]) if not prior_year.empty else None),
        "unit": unit,
    }


def _big_move(key: str, s: pd.Series, unit: str) -> Optional[dict]:
    """The last daily change against the volatility of the changes before it."""
    moves = (s.diff() * 100) if unit == "bp" else (s.pct_change(fill_method=None) * 100)
    moves = moves.dropna()
    if len(moves) <= BIG_MOVE_WINDOW // 2:
        return None
    last, past = float(moves.iloc[-1]), moves.iloc[-1 - BIG_MOVE_WINDOW:-1]
    sd = float(past.std())
    if not sd > 0 or abs(last) / sd < BIG_MOVE_SIGMAS:
        return None
    return {"key": key, "d1": _num(last, 2), "unit": unit,
            "sigmas": _num(abs(last) / sd, 1), "date": _day(s.index[-1])}


def _data_quality(ma: MacroAnalyzer, report: pd.DataFrame, run_date: pd.Timestamp) -> dict:
    stale   = sorted(report.index[report.status == "stale"])
    missing = sorted(report.index[report.status == "missing"])
    cutoff = pd.Timestamp(np.busday_offset(run_date.date(), -JUMP_RECENT_BDAYS, roll="forward"))
    jumps = [{"series": name, "date": _day(d)}
             for name, dates in report.jump_dates.items() for d in dates if d >= cutoff]
    fred = "ok" if ma.fred_api_key else "no_api_key"
    degraded = bool(stale or missing) or fred != "ok"
    return {"status": "degraded" if degraded else "ok", "stale": stale,
            "missing": missing, "fred": fred, "jumps": jumps}


# ── threshold crossings ─────────────────────────────────────

def threshold_crossings(prev: Optional[dict], cur: dict) -> list:
    """Plain-language changes between two snapshot documents (Greek, for the mail)."""
    if not prev:
        return []
    out = []

    def level(doc, key):
        return doc.get("levels", {}).get(key)

    for key, label in (("curve_10y_3m_pp", "10Y−3M"), ("curve_10y_2y_pp", "10Y−2Y")):
        a, b = level(prev, key), level(cur, key)
        if a is not None and b is not None and (a < 0) != (b < 0):
            word = "αναστράφηκε (κάτω από το 0)" if b < 0 else "ξαναπέρασε πάνω από το 0"
            out.append(f"Η καμπύλη {label} {word}: {a:+.2f} → {b:+.2f} pp")

    a, b = level(prev, "vix"), level(cur, "vix")
    if a is not None and b is not None:
        for t in (VIX_HIGH, VIX_STRESS):
            if (a > t) != (b > t):
                word = "πέρασε πάνω από" if b > t else "έπεσε κάτω από"
                out.append(f"Ο VIX {word} το {t}: {a:.1f} → {b:.1f}")

    a, b = prev.get("probit_category"), cur.get("probit_category")
    if a and b and a != b:
        out.append(f"Η κατηγορία πιθανότητας ύφεσης άλλαξε: {a} → {b}")

    pm, cm = prev.get("model_view_unvalidated", {}), cur.get("model_view_unvalidated", {})
    for key, label in (("cycle_phase_raw", "Η ωμή φάση κύκλου"),
                       ("cycle_phase", "Η επιβεβαιωμένη φάση κύκλου"),
                       ("risk_mode", "Το risk mode"),
                       ("inflation_env", "Το inflation environment")):
        a, b = pm.get(key), cm.get(key)
        if a and b and a != b:
            out.append(f"{label} άλλαξε: {a} → {b}")
    return out


# ── build ───────────────────────────────────────────────────

def build_snapshot(
    ma: MacroAnalyzer,
    run_date: Optional[pd.Timestamp] = None,
    prev: Optional[dict] = None,
    generated_at: Optional[datetime] = None,
    economy: Optional[tuple] = None,
    eurusd: Optional[tuple] = None,
) -> dict:
    """
    The schema v1 document for the latest day of a loaded MacroAnalyzer.
    economy / eurusd are the results of macro_economy.fetch_economy / fetch_eurusd;
    left out, those fields are null.
    """
    run_date = pd.Timestamp(run_date if run_date is not None else pd.Timestamp.today()).normalize()
    report = ma.data_quality_report(today=run_date)
    usable = set(report.index[report.status == "ok"])
    snap = ma.get_snapshot()
    row = ma.get_indicators().loc[snap.date]

    series = {key: (_level_series(ma, names, usable), unit)
              for key, (names, unit) in LEVELS.items()}
    eurusd_series, eurusd_problems = eurusd if eurusd is not None else (None, [])
    series["eurusd"] = (eurusd_series, "pct")
    gold = series["gold_usd_oz"][0]
    gold_eur = None
    if gold is not None and eurusd_series is not None:
        g, fx = gold.align(eurusd_series, join="inner")       # same-date conversion
        gold_eur = g / fx if not g.empty else None
    series["gold_eur_oz"] = (gold_eur, "pct")

    levels, dates, changes, big_moves = {}, {}, {}, []
    for key, (s, unit) in series.items():
        if s is None:
            levels[key] = dates[key] = changes[key] = None
            continue
        levels[key] = _num(s.iloc[-1])
        dates[key] = _day(s.index[-1])
        changes[key] = _changes(s, unit)
        move = None if key in BIG_MOVE_SKIP else _big_move(key, s, unit)
        if move:
            big_moves.append(move)
    big_moves.sort(key=lambda m: -m["sigmas"])
    economy_entries, economy_problems = economy if economy is not None else ({}, [])

    ratios = {}
    for key, (value, z, pct, inputs) in RATIOS.items():
        if all(n in usable for n in inputs):
            ratios[key] = {"value": _num(row.get(value), 6), "z": _num(row.get(z), 2),
                           "pct": _num(row.get(pct), 1)}
        else:
            ratios[key] = {"value": None, "z": None, "pct": None}

    curve_ok = {"yield_10y", "yield_3m"} <= usable
    vix_ok = "vix" in usable

    quality = _data_quality(ma, report, run_date)
    extra = list(economy_problems) + list(eurusd_problems)
    quality["extra"] = extra          # informational series (macro_economy.py)
    if extra:
        quality["status"] = "degraded"

    doc = {
        "schema_version": SCHEMA_VERSION,
        "as_of": _day(snap.date),
        "generated_at": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "data_quality": quality,
        "levels": levels,
        "level_dates": dates,
        "changes": changes,
        "economy": economy_entries,
        "big_moves": big_moves,
        "ratios": ratios,
        "probit_recession_12m_pct": _num(snap.probit_recession_prob, 1) if curve_ok else None,
        "probit_category": _txt(snap.probit_signal) if curve_ok else None,
        "vix_mean_reversion": {
            "lt_mean": _num(snap.vix_lt_mean, 2),
            "z": _num(snap.vix_mr_zscore, 2),
            "half_life_days": _num(snap.vix_half_life, 1),
            "band_1up": _num(snap.vix_band_1up, 2),
            "band_2up": _num(snap.vix_band_2up, 2),
            "signal": _txt(snap.vix_mr_signal),
        } if vix_ok else None,
        "model_view_unvalidated": {
            "cycle_phase": snap.cycle_phase,
            "cycle_phase_raw": snap.cycle_phase_raw,
            "phase_change_pending": bool(snap.phase_change_pending),
            "weeks_in_candidate": int(snap.weeks_in_candidate),
            "risk_mode": snap.risk_mode,
            "inflation_env": snap.inflation_env,
            "macro_score": _num(snap.macro_score, 2),
            "signals": {name: {"direction": sig.direction, "label": sig.label}
                        for name, sig in snap.signals.items()},
        },
    }
    doc["threshold_crossings_vs_prev_day"] = threshold_crossings(prev, doc)
    return doc


# ── storage ─────────────────────────────────────────────────

def _read_log(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue            # a damaged line must not stop the daily mail
    return out


def previous_snapshot(as_of: str, path: Path = LOG_PATH) -> Optional[dict]:
    """Latest logged snapshot strictly older than `as_of`."""
    older = [d for d in _read_log(path) if d.get("as_of", "") < as_of]
    return max(older, key=lambda d: d["as_of"]) if older else None


def save_snapshot(doc: dict, snapshot_dir: Path = SNAPSHOT_DIR, log_path: Path = LOG_PATH) -> None:
    """
    Writes snapshots/<as_of>.json and the log line for that date. Re-running the same
    day replaces that day's entry; other lines are kept byte for byte, because the log
    is the only point-in-time history and cannot be rebuilt later.
    """
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pretty = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)
    (snapshot_dir / f"{doc['as_of']}.json").write_text(pretty + "\n", encoding="utf-8")

    line = json.dumps(doc, ensure_ascii=False, allow_nan=False)
    kept = []
    if log_path.exists():
        for old in log_path.read_text(encoding="utf-8").splitlines():
            try:
                same_day = json.loads(old).get("as_of") == doc["as_of"]
            except json.JSONDecodeError:
                same_day = False
            if not same_day:
                kept.append(old)
    log_path.write_text("\n".join(kept + [line]) + "\n", encoding="utf-8", newline="\n")


# ── daily run ───────────────────────────────────────────────

HISTORY_START = "2000-01-01"
_SECRETS = ("FRED_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "GMAIL_USER", "GMAIL_APP_PASSWORD",
            "ALERT_RECIPIENT")


def collect(run_date: pd.Timestamp, env) -> dict:
    """Downloads everything and returns the snapshot document (nothing is stored)."""
    key = env.get("FRED_API_KEY") or None
    with tempfile.TemporaryDirectory() as cache:
        ma = MacroAnalyzer(cache_folder=cache, fred_api_key=key)
        ma.load(start=HISTORY_START, force_refresh=True, end=_expected_last_bday(run_date))
    return build_snapshot(ma, run_date=run_date,
                          economy=macro_economy.fetch_economy(key, run_date),
                          eurusd=macro_economy.fetch_eurusd(run_date))


def _stored_earlier(doc: dict, log_path: Path) -> bool:
    """True if an earlier DAY already stored this as_of. A re-run on the same day may
    replace its entry; a later day must not rewrite what was seen the first time."""
    return any(d.get("as_of") == doc["as_of"]
               and str(d.get("generated_at", ""))[:10] < doc["generated_at"][:10]
               for d in _read_log(log_path))


def _scrub(text: str, env) -> str:
    for name in _SECRETS:
        value = env.get(name)
        if value and len(value) >= 4:
            text = text.replace(value, "***")
    return text


def _deliver(subject: str, text: str, html: Optional[str], env, send) -> bool:
    """Sends, or prints on a dry run. False if the mail could not be sent."""
    if env.get("ALERT_DRY_RUN") == "1":
        print(f"\nDRY RUN — Subject: {subject}\n\n{text}")
        return True
    try:
        send(subject, text, html, env=env)
    except Exception as exc:
        print(f"Mail NOT sent: {type(exc).__name__}: {_scrub(str(exc), env)}")
        return False
    if env.get("MACRO_SENT_MARKER"):
        Path(env["MACRO_SENT_MARKER"]).write_text("sent\n", encoding="utf-8")
    print("Mail sent.")
    return True


def run(env=None, run_date: Optional[pd.Timestamp] = None, collect=collect,
        commentary=macro_claude.get_commentary, send=macro_send.send_mail) -> int:
    """The whole daily job. Returns the process exit code."""
    env = os.environ if env is None else env
    run_date = pd.Timestamp(run_date if run_date is not None else pd.Timestamp.today()).normalize()
    data_dir = Path(env.get("MACRO_DATA_DIR") or ".")
    snapshot_dir, log_path = data_dir / SNAPSHOT_DIR, data_dir / LOG_PATH
    dry = env.get("ALERT_DRY_RUN") == "1"

    try:
        doc = collect(run_date, env)
        prev = previous_snapshot(doc["as_of"], log_path)
        doc["run_date"] = _day(run_date)
        doc["no_new_data"] = _stored_earlier(doc, log_path)
        doc["threshold_crossings_vs_prev_day"] = (
            [] if doc["no_new_data"] else threshold_crossings(prev, doc))

        result = commentary(doc)
        doc["claude"] = result.meta if result.error is None else {"error": result.error}

        if not dry and not doc["no_new_data"]:
            try:
                save_snapshot(doc, snapshot_dir, log_path)
            except Exception as exc:        # the mail still goes out, and says so
                doc["data_quality"]["status"] = "degraded"
                doc["data_quality"].setdefault("extra", []).append(
                    f"το snapshot δεν αποθηκεύτηκε: {type(exc).__name__}")

        view = dict(prev_as_of=prev["as_of"] if prev else None,
                    commentary=result.sections, commentary_error=result.error)
        subject = macro_mail.subject(doc, (result.meta or {}).get("headline"))
        text = macro_mail.render_text(doc, **view)
        html = macro_mail.render_html(doc, **view)
    except Exception:
        report = _scrub(traceback.format_exc(), env)
        print(report)
        _deliver(f"⚠️ 🌍 Macro Daily — {_day(run_date)} — δεν έτρεξε",
                 "Το σημερινό run απέτυχε.\n\n" + report, None, env, send)
        return 1

    return 0 if _deliver(subject, text, html, env, send) else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):      # the Windows console is not UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(run())
