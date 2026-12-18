"""
Daily mail: renders a schema v1 snapshot (see macro_daily.py) as subject, plain text
and simple HTML. Pure formatting: no downloads, no calculations, no sending.

Section order is fixed: data status, rates, metals and commodities, ratios, credit /
dollar / volatility, equities, US economy, recession probability, big moves, what
changed, model view (unvalidated), overall commentary. A missing value is shown as "—", never as zero or
an older number.

`commentary` is the dict returned by macro_claude: one entry per data table (see
TABLE_COMMENT_KEYS) shown under that table, plus "summary", "news" and "calendar"
for the closing section.
"""

import html
import unicodedata
from typing import Optional

DASH = "—"

RATES = (("3M", "ust_3m_pct", "%"), ("2Y *", "ust_2y_pct", "%"), ("10Y", "ust_10y_pct", "%"),
         ("30Y", "ust_30y_pct", "%"), ("Real 10Y *", "real_10y_pct", "%"),
         ("10Y−3M", "curve_10y_3m_pp", " pp"), ("10Y−2Y *", "curve_10y_2y_pp", " pp"))

COMMODITIES = (("Χρυσός ($/oz)", "gold_usd_oz", 1), ("Ασήμι ($/oz)", "silver_usd_oz", 2),
               ("Πλατίνα ($/oz)", "platinum_usd_oz", 1), ("Χαλκός ($/lb)", "copper_usd_lb", 3),
               ("WTI ($/bbl)", "oil_wti_usd", 2))

RATIO_ROWS = (("Cu/Au", "copper_gold", 6), ("Au/Ag", "gold_silver", 1), ("Au/Oil", "gold_oil", 1))

EQUITIES = (("SPY (S&P 500)", "spy"), ("QQQ (Nasdaq 100)", "qqq"))

TABLE_COMMENT_KEYS = ("rates", "commodities", "ratios", "credit", "equities", "economy")

# (label, key, decimals, suffix, period format: "m" month, "d" day)
ECONOMY = (("CPI (ετήσιος)", "cpi_yoy_pct", 1, "%", "m"),
           ("Core PCE (ετήσιος)", "core_pce_yoy_pct", 1, "%", "m"),
           ("Ανεργία", "unemployment_pct", 1, "%", "m"),
           ("Νέες αιτήσεις ανεργίας", "initial_claims_k", 0, "k", "d"),
           ("Breakeven πληθωρισμού 10Y", "breakeven_10y_pct", 2, "%", "d"))

MOVE_LABELS = {
    "gold_usd_oz": "Χρυσός", "silver_usd_oz": "Ασήμι", "platinum_usd_oz": "Πλατίνα",
    "copper_usd_lb": "Χαλκός", "oil_wti_usd": "WTI", "gold_eur_oz": "Χρυσός σε EUR",
    "ust_3m_pct": "Απόδοση 3M", "ust_2y_pct": "Απόδοση 2Y", "ust_10y_pct": "Απόδοση 10Y",
    "ust_30y_pct": "Απόδοση 30Y", "real_10y_pct": "Real 10Y", "curve_10y_3m_pp": "Καμπύλη 10Y−3M",
    "curve_10y_2y_pp": "Καμπύλη 10Y−2Y", "hy_oas_pct": "HY OAS", "dxy": "DXY", "eurusd": "EUR/USD",
    "vix": "VIX", "spy": "SPY", "qqq": "QQQ",
}

PROBIT_LABELS = {"low": "χαμηλή", "elevated": "αυξημένη", "high": "υψηλή", "critical": "κρίσιμη"}

WARNING_CATEGORIES = ("high", "critical")      # probit > 30%: docs/PHASE3_DIRECTION.md
WARNING_NOTE = ("Κανόνας: πιθανότητα ύφεσης > 30%. Στο 2003–2026 (in-sample) ήταν ενεργός πριν από 3 από "
                "5 πτώσεις SPY ≥ 15%, για το 12% του χρόνου. Δεν έχει ελεγχθεί προς τα εμπρός: "
                "δεν είναι σήμα συναλλαγής.")

MODEL_FOOTNOTE = (
    "Η φάση, το risk mode, το inflation environment και το score δεν έχουν επικυρωθεί. "
    "Τα όρια ρυθμίστηκαν πάνω στο ίδιο ιστορικό και δεν έχουν ελεγχθεί out-of-sample. "
    "Ο έλεγχος της Φάσης 2 (Δεκέμβριος 2026, in-sample) δεν επιβεβαίωσε ότι η φάση προειδοποιεί "
    "για μεγάλες πτώσεις. Δεν είναι σύσταση επένδυσης."
)


# ── formatting ──────────────────────────────────────────────

def _fmt(x, digits=2, suffix="") -> str:
    return DASH if x is None else f"{x:,.{digits}f}{suffix}"


def _sig(x, digits=1, suffix="") -> str:
    if x is None:
        return DASH
    if round(x, digits) == 0:
        return f"{0:.{digits}f}{suffix}"
    return f"{x:+,.{digits}f}{suffix}"


def _short_date(iso: Optional[str]) -> str:
    return DASH if not iso else f"{iso[8:10]}/{iso[5:7]}"


def _words(x: Optional[str]) -> str:
    return DASH if not x else x.replace("_", " ")


def _chg(doc, key, field, digits, suffix="") -> str:
    c = doc["changes"].get(key)
    return _sig(c[field] if c else None, digits, suffix)


def subject(doc: dict, headline: Optional[str] = None) -> str:
    warn = "" if doc["data_quality"]["status"] == "ok" else "⚠️ "
    tail = " ".join((headline or "").split()) or "δεδομένα μόνο"
    return f"{warn}🌍 Macro Daily — {doc['as_of']} — {tail}"


def _upper(x: str) -> str:
    """Greek capitals are written without the tonos; str.upper() keeps it."""
    decomposed = unicodedata.normalize("NFD", x.upper())
    return unicodedata.normalize("NFC", decomposed.replace("\u0301", ""))


# ── sections ────────────────────────────────────────────────
# A section is {"key", "title", "table": (header, rows) | None, "lines": [...],
#               "muted": bool, "comment": str | None}

def _section(title, table=None, lines=(), muted=False, key=None) -> dict:
    return {"key": key, "title": title, "table": table, "lines": list(lines),
            "muted": muted, "comment": None}


def _status(doc) -> dict:
    q = doc["data_quality"]
    lines = []
    if doc.get("no_new_data"):
        lines.append(f"Δεν υπάρχει νέα συνεδρίαση μετά τις {_short_date(doc['as_of'])}: "
                     "οι τιμές είναι οι ίδιες με του προηγούμενου mail.")
    if q["status"] == "ok":
        lines.append("Όλες οι σειρές είναι ενημερωμένες.")
    if q.get("fred") == "no_api_key":
        lines.append("Χωρίς FRED API key: λείπουν 2Y, real 10Y και HY OAS.")
    if q["missing"]:
        lines.append("Λείπουν: " + ", ".join(q["missing"]))
    if q["stale"]:
        lines.append("Παλιές (δεν εμφανίζονται τιμές): " + ", ".join(q["stale"]))
    if q.get("extra"):
        lines.append("Πληροφοριακές σειρές με πρόβλημα: " + ", ".join(q["extra"]))
    if q["jumps"]:
        lines.append("Ασυνήθιστα άλματα (>8σ, πιθανό futures roll): "
                     + ", ".join(f"{j['series']} {_short_date(j['date'])}" for j in q["jumps"]))
    return _section("Κατάσταση δεδομένων", lines=lines)


def _rates(doc) -> dict:
    rows = [[label, _fmt(doc["levels"].get(key), 2, unit),
             _chg(doc, key, "d1", 0), _chg(doc, key, "d5", 0), _chg(doc, key, "m1", 0),
             _short_date(doc["level_dates"].get(key))]
            for label, key, unit in RATES]
    return _section("Επιτόκια & καμπύλη", key="rates", table=
                    (["", "Επίπεδο", "Δ1d bp", "Δ5d bp", "Δ1m bp", "Ημ/νία"], rows),
                    lines=["* από FRED, συνήθως μία ημέρα πίσω."])


def _commodities(doc) -> dict:
    rows = [[label, _fmt(doc["levels"].get(key), digits),
             *(_chg(doc, key, f, 1, "%") for f in ("d1", "d5", "m1", "ytd")),
             _short_date(doc["level_dates"].get(key))]
            for label, key, digits in COMMODITIES]
    rows.insert(1, ["Χρυσός (€/oz)", _fmt(doc["levels"].get("gold_eur_oz"), 1),
                    *(_chg(doc, "gold_eur_oz", f, 1, "%") for f in ("d1", "d5", "m1", "ytd")),
                    _short_date(doc["level_dates"].get("gold_eur_oz"))])
    return _section("Πολύτιμα μέταλλα & εμπορεύματα",
                    (["", "Τιμή", "Δ1d", "Δ5d", "Δ1m", "YTD", "Ημ/νία"], rows), key="commodities")


def _equities(doc) -> dict:
    rows = [[label, _fmt(doc["levels"].get(key), 2),
             *(_chg(doc, key, f, 1, "%") for f in ("d1", "d5", "m1", "ytd")),
             _short_date(doc["level_dates"].get(key))]
            for label, key in EQUITIES]
    return _section("Μετοχικοί δείκτες (ETF)",
                    (["", "Τιμή", "Δ1d", "Δ5d", "Δ1m", "YTD", "Ημ/νία"], rows), key="equities")


def _ratios(doc) -> dict:
    rows = []
    for label, key, digits in RATIO_ROWS:
        r = doc["ratios"][key]
        rows.append([label, _fmt(r["value"], digits), _sig(r["z"], 2), _fmt(r["pct"], 0)])
    return _section("Λόγοι", (["", "Τιμή", "z-score", "Percentile"], rows), key="ratios")


def _credit(doc) -> dict:
    lv, dt = doc["levels"], doc["level_dates"]
    hyg = doc["ratios"]["hyg_lqd"]
    # HY OAS: FRED history is short, so level and 1-day change only (no z-score).
    rows = [
        ["HY OAS *", _fmt(lv.get("hy_oas_pct"), 2, "%"), _chg(doc, "hy_oas_pct", "d1", 0, " bp"),
         _short_date(dt.get("hy_oas_pct"))],
        ["HYG/LQD", _fmt(hyg["value"], 3), f"z {_sig(hyg['z'], 2)}", DASH if hyg["value"] is None else _short_date(doc["as_of"])],
        ["DXY", _fmt(lv.get("dxy"), 2), _chg(doc, "dxy", "d1", 1, "%"), _short_date(dt.get("dxy"))],
        ["EUR/USD (6E)", _fmt(lv.get("eurusd"), 4), _chg(doc, "eurusd", "d1", 1, "%"),
         _short_date(dt.get("eurusd"))],
        ["VIX", _fmt(lv.get("vix"), 1), _chg(doc, "vix", "d1", 1, "%"), _short_date(dt.get("vix"))],
    ]
    lines = []
    v = doc.get("vix_mean_reversion")
    if v:
        lines.append(f"VIX mean reversion: z {_sig(v['z'], 2)} από τον μακροχρόνιο μέσο "
                     f"{_fmt(v['lt_mean'], 1)}, half-life {_fmt(v['half_life_days'], 1)} ημέρες "
                     f"({_words(v['signal'])}).")
    else:
        lines.append("VIX mean reversion: δεν υπάρχουν δεδομένα.")
    return _section("Credit, δολάριο, μεταβλητότητα",
                    (["", "Επίπεδο", "Μεταβολή 1d / z", "Ημ/νία"], rows), lines, key="credit")


def _economy(doc) -> dict:
    eco = doc.get("economy") or {}
    hi, lo = eco.get("fed_funds_upper_pct"), eco.get("fed_funds_lower_pct")

    def band(field):
        if not hi or not lo or hi[field] is None or lo[field] is None:
            return DASH
        return f"{lo[field]:.2f}–{hi[field]:.2f}%"

    rows = [["Επιτόκιο Fed", band("value"), band("previous"), DASH if not hi else _short_date(hi["date"])]]
    for label, key, digits, suffix, period in ECONOMY:
        e = eco.get(key) or {}
        date = e.get("date")
        when = DASH if not date else (f"{date[5:7]}/{date[:4]}" if period == "m" else _short_date(date))
        rows.append([label, _fmt(e.get("value"), digits, suffix),
                     _fmt(e.get("previous"), digits, suffix), when])
    return _section("Πραγματική οικονομία (ΗΠΑ)", (["", "Τελευταία", "Προηγούμενη", "Περίοδος"], rows),
                    ["Από FRED. Δεν μπαίνουν στο score.",
                     "Το επιτόκιο Fed ενημερώνεται στο FRED μία-δύο ημέρες μετά την απόφαση."],
                    key="economy")


def _big_moves(doc) -> dict:
    lines = [f"• {MOVE_LABELS.get(m['key'], m['key'])}: "
             f"{_sig(m['d1'], 0 if m['unit'] == 'bp' else 1, ' bp' if m['unit'] == 'bp' else '%')} "
             f"({m['sigmas']:.1f}σ, {_short_date(m['date'])})"
             for m in doc.get("big_moves", [])] or ["Καμία κίνηση πάνω από 2σ."]
    return _section("Μεγάλες κινήσεις της ημέρας", lines=lines)


def _recession(doc) -> dict:
    p, cat = doc["probit_recession_12m_pct"], doc["probit_category"]
    if p is None:
        lines = ["Δεν υπολογίζεται (λείπει η καμπύλη 10Y−3M)."]
    else:
        active = cat in WARNING_CATEGORIES
        lines = [f"{p:.1f}% — {PROBIT_LABELS.get(cat, _words(cat))}.",
                 "Προειδοποίηση μεγάλων πτώσεων: " + ("ΕΝΕΡΓΗ" if active else "ανενεργή") + ".",
                 WARNING_NOTE,
                 "Probit Estrella & Mishkin σε ημερήσια καμπύλη 10Y−3M: προσέγγιση."]
    return _section("Πιθανότητα ύφεσης 12 μηνών", lines=lines)


def _changed(doc, prev_as_of) -> dict:
    if doc.get("no_new_data"):
        return _section("Τι άλλαξε από χθες", lines=["Καμία νέα συνεδρίαση."])
    if prev_as_of is None:
        lines = ["Δεν υπάρχει προηγούμενο snapshot για σύγκριση."]
    else:
        lines = [f"• {c}" for c in doc["threshold_crossings_vs_prev_day"]] or \
                ["Κανένα όριο δεν διασταυρώθηκε."]
    title = "Τι άλλαξε από χθες" if prev_as_of is None else \
            f"Τι άλλαξε από το προηγούμενο snapshot ({_short_date(prev_as_of)})"
    return _section(title, lines=lines)


def _model(doc) -> dict:
    m = doc["model_view_unvalidated"]
    pending = (f"ναι, {m['weeks_in_candidate']} εβδομάδες προς {_words(m['cycle_phase_raw'])}"
               if m["phase_change_pending"] else "όχι")
    rows = [["Φάση (επιβεβαιωμένη)", _words(m["cycle_phase"])],
            ["Φάση (ωμή)", _words(m["cycle_phase_raw"])],
            ["Εκκρεμής αλλαγή", pending],
            ["Risk mode", _words(m["risk_mode"])],
            ["Inflation env", _words(m["inflation_env"])],
            ["Macro score (0–10)", _fmt(m["macro_score"], 2)]]
    return _section("Άποψη μοντέλου (ΜΗ ΕΠΙΚΥΡΩΜΕΝΗ)", ([], rows), [MODEL_FOOTNOTE], muted=True)


def _commentary(commentary, error) -> dict:
    lines = []
    for key, heading in (("summary", None), ("news", "Νέα του τελευταίου 24ώρου"),
                         ("calendar", "Ημερολόγιο επόμενων 5 εργάσιμων")):
        text = (commentary or {}).get(key, "").strip()
        if not text:
            continue
        if heading:
            lines += ["", f"{heading}:"]
        lines += text.split("\n")
    if not commentary:
        lines = [f"Χωρίς σχολιασμό σήμερα: {error or 'δεν ζητήθηκε'}."]
    return _section("Συνολική εικόνα (σχολιασμός Claude)", lines=lines)


def sections(doc, prev_as_of=None, commentary=None, commentary_error=None) -> list:
    out = [_status(doc), _rates(doc), _commodities(doc), _ratios(doc), _credit(doc),
           _equities(doc), _economy(doc), _recession(doc), _big_moves(doc),
           _changed(doc, prev_as_of), _model(doc),
           _commentary(commentary, commentary_error)]
    for s in out:
        if s["key"] in TABLE_COMMENT_KEYS:
            s["comment"] = (commentary or {}).get(s["key"], "").strip() or None
    return out


# ── renderers ───────────────────────────────────────────────

def render_text(doc, prev_as_of=None, commentary=None, commentary_error=None) -> str:
    out = [f"Macro Daily — δεδομένα {doc['as_of']}", ""]
    for s in sections(doc, prev_as_of, commentary, commentary_error):
        out.append(_upper(s["title"]))
        if s["table"]:
            header, rows = s["table"]
            grid = ([header] if header else []) + rows
            widths = [max(len(r[i]) for r in grid) for i in range(len(grid[0]))]
            for r in grid:
                cells = [r[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(r[1:], widths[1:])]
                out.append("  ".join(cells).rstrip())
        out.extend(s["lines"])
        if s["comment"]:
            out.append(f"Claude: {s['comment']}")
        out.append("")
    return "\n".join(out)


def render_html(doc, prev_as_of=None, commentary=None, commentary_error=None) -> str:
    """Inline styles only: mail clients drop <style> blocks and scripts."""
    e = html.escape
    cell = "padding:3px 8px;border-bottom:1px solid #e5e5e5;white-space:nowrap;text-align:"
    out = ['<div style="font-family:Arial,Helvetica,sans-serif;font-size:14px;color:#1a1a1a;max-width:680px">',
           f'<h2 style="font-size:18px;margin:0 0 12px">Macro Daily — δεδομένα {e(doc["as_of"])}</h2>']
    for s in sections(doc, prev_as_of, commentary, commentary_error):
        colour = "color:#6b6b6b;font-size:13px;" if s["muted"] else ""
        out.append(f'<div style="margin:0 0 18px;{colour}">')
        out.append(f'<h3 style="font-size:15px;margin:0 0 6px">{e(s["title"])}</h3>')
        if s["table"]:
            header, rows = s["table"]
            out.append('<table style="border-collapse:collapse">')
            if header:
                out.append("<tr>" + "".join(
                    f'<th style="{cell}{"left" if i == 0 else "right"};font-weight:normal;color:#6b6b6b">{e(h)}</th>'
                    for i, h in enumerate(header)) + "</tr>")
            for r in rows:
                out.append("<tr>" + "".join(
                    f'<td style="{cell}{"left" if i == 0 else "right"}">{e(c)}</td>'
                    for i, c in enumerate(r)) + "</tr>")
            out.append("</table>")
        out.extend(f'<div style="margin-top:4px;white-space:pre-wrap">{e(line) or "&nbsp;"}</div>'
                   for line in s["lines"])
        if s["comment"]:
            out.append('<div style="margin-top:8px;padding:8px 10px;background:#f3f6fa;'
                       'border-left:3px solid #5b7db1;white-space:pre-wrap">'
                       f'<b>Claude:</b> {e(s["comment"])}</div>')
        out.append("</div>")
    out.append("</div>")
    return "\n".join(out)
