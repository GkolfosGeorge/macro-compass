"""
Informational series for the daily mail only: a few US economy figures from FRED and
EUR/USD (the CME euro future) from Yahoo. They are NOT part of MacroAnalyzer: nothing here enters the
indicators, the phase classification or the score.

FRED serves the latest revision of each figure. The daily snapshot log is therefore
the record of what was known on each day.

Every failure leaves that figure as None and names it; nothing raises.
"""

from typing import Callable, Optional

import pandas as pd

from macro_analyzer import _download_symbol

# key -> (FRED id, transform, max age of the observation date in calendar days)
# Monthly observations are dated the 1st of the month they describe and are published
# 2-8 weeks after it ends, so ~100 days old is still the latest release.
SERIES = {
    "fed_funds_upper_pct": ("DFEDTARU", "level", 7),
    "fed_funds_lower_pct": ("DFEDTARL", "level", 7),
    "breakeven_10y_pct":   ("T10YIE",   "level", 7),
    "cpi_yoy_pct":         ("CPIAUCSL", "yoy", 100),
    "core_pce_yoy_pct":    ("PCEPILFE", "yoy", 100),
    "unemployment_pct":    ("UNRATE",   "level", 100),
    "initial_claims_k":    ("ICSA",     "thousands", 21),
}
STEP_SERIES = ("fed_funds_upper_pct", "fed_funds_lower_pct")  # "previous" = previous setting

# The CME euro future, not the spot ticker "EURUSD=X": Yahoo's daily Close of the spot
# ticker is in effect the previous day's level (checked December 2026: correlation of
# its daily change with DXY +0.2 on the same date, -0.96 one day later; the future gives
# -0.98 on the same date). The future also closes with GC=F, which it converts to EUR.
# It differs from spot by the carry and has a small step at each quarterly roll.
EURUSD_SYMBOL = "6E=F"
EURUSD_MAX_AGE_DAYS = 5


def _transform(s: pd.Series, how: str) -> pd.Series:
    s = s.sort_index()
    if how == "yoy":
        # Same calendar month a year earlier, by date: a missing month gives no value
        # instead of silently comparing with the wrong month.
        base = pd.Series([s.get(d - pd.DateOffset(years=1)) for d in s.index],
                         index=s.index, dtype=float)
        return (s / base - 1) * 100
    return s / 1000 if how == "thousands" else s


def _entry(key: str, s: pd.Series) -> dict:
    last = float(s.iloc[-1])
    earlier = s.iloc[:-1].dropna()
    if key in STEP_SERIES:
        earlier = earlier[earlier != last]
    return {
        "value": round(last, 2),
        "previous": round(float(earlier.iloc[-1]), 2) if not earlier.empty else None,
        "date": s.index[-1].strftime("%Y-%m-%d"),
    }


def _fred_fetcher(api_key: str) -> Callable[[str, str], pd.Series]:
    from fredapi import Fred
    fred = Fred(api_key=api_key)
    return lambda series_id, start: fred.get_series(series_id, observation_start=start)


def fetch_economy(api_key: Optional[str], run_date: pd.Timestamp, fetch=None) -> tuple:
    """(entries, problems). entries: key -> {value, previous, date} or None."""
    entries = {key: None for key in SERIES}
    if not api_key and fetch is None:
        return entries, []                      # reported once as "no FRED key"
    problems = []
    start = (run_date - pd.DateOffset(years=3)).strftime("%Y-%m-%d")
    for key, (series_id, how, max_age) in SERIES.items():
        try:
            fetch = fetch or _fred_fetcher(api_key)
            raw = fetch(series_id, start).dropna()
            raw.index = pd.to_datetime(raw.index)
            raw = raw[raw.index < run_date]
            s = _transform(raw, how)
            if s.empty or pd.isna(s.iloc[-1]):
                problems.append(f"{series_id}: χωρίς τιμή")
            elif (run_date - s.index[-1]).days > max_age:
                problems.append(f"{series_id}: παλιά ({s.index[-1]:%Y-%m-%d})")
            else:
                entries[key] = _entry(key, s)
        except Exception as exc:     # only the type: messages could carry the request URL
            problems.append(f"{series_id}: {type(exc).__name__}")
    return entries, problems


def fetch_eurusd(run_date: pd.Timestamp, download=_download_symbol) -> tuple:
    """(daily series up to the day before run_date or None, problems)."""
    try:
        start = (run_date - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        s = download(EURUSD_SYMBOL, start)
        if s is not None:
            s = s[(s.index < run_date) & (s > 0)].dropna()
            s = s[s.index.dayofweek < 5]
        if s is None or s.empty:
            return None, ["EURUSD: λείπει"]
        if (run_date - s.index[-1]).days > EURUSD_MAX_AGE_DAYS:
            return None, [f"EURUSD: παλιά ({s.index[-1]:%Y-%m-%d})"]
        return s, []
    except Exception as exc:
        return None, [f"EURUSD: {type(exc).__name__}"]
