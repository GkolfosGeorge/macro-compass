"""
7.3: mail subject and body built from a snapshot document. Offline.
"""

import copy

import pytest

import macro_daily as md
import macro_mail as mm

TITLES = ["Κατάσταση δεδομένων", "Επιτόκια & καμπύλη", "Πολύτιμα μέταλλα & εμπορεύματα", "Λόγοι",
          "Credit, δολάριο, μεταβλητότητα", "Μετοχικοί δείκτες (ETF)", "Πραγματική οικονομία (ΗΠΑ)",
          "Πιθανότητα ύφεσης 12 μηνών", "Μεγάλες κινήσεις της ημέρας", "Τι άλλαξε από χθες",
          "Άποψη μοντέλου (ΜΗ ΕΠΙΚΥΡΩΜΕΝΗ)", "Συνολική εικόνα (σχολιασμός Claude)"]


def _doc():
    levels = {k: 100.0 for k in md.LEVELS}
    levels.update(ust_10y_pct=4.94, vix=20.7, hy_oas_pct=3.6)
    changes = {k: {"d1": 1.0, "d5": -2.0, "m1": 3.0, "ytd": 4.0, "unit": u}
               for k, (_, u) in md.LEVELS.items()}
    return {
        "schema_version": 1, "as_of": "2026-12-09", "generated_at": "x",
        "data_quality": {"status": "ok", "stale": [], "missing": [], "fred": "ok", "jumps": []},
        "levels": levels, "level_dates": {k: "2026-12-09" for k in md.LEVELS}, "changes": changes,
        "ratios": {k: {"value": 1.5, "z": 0.5, "pct": 60.0} for k in md.RATIOS},
        "probit_recession_12m_pct": 13.2, "probit_category": "low",
        "vix_mean_reversion": {"lt_mean": 19.2, "z": 0.3, "half_life_days": 3.3,
                               "band_1up": 24.0, "band_2up": 29.0, "signal": "normal"},
        "model_view_unvalidated": {
            "cycle_phase": "early_contraction", "cycle_phase_raw": "late_contraction",
            "phase_change_pending": True, "weeks_in_candidate": 4, "risk_mode": "risk_off",
            "inflation_env": "stagflation", "macro_score": 1.25, "signals": {}},
        "threshold_crossings_vs_prev_day": [],
    }


def test_sections_come_in_the_agreed_order():
    for body in (mm.render_text(_doc()), mm.render_html(_doc())):
        marks = [mm._upper(t) if "<div" not in body else t.replace("&", "&amp;") for t in TITLES]
        positions = [body.index(m) for m in marks]
        assert positions == sorted(positions)


def test_every_probit_category_of_the_analyzer_has_a_greek_label():
    # The categories come from the pd.cut labels in MacroAnalyzer ("low" ... "critical").
    assert set(mm.PROBIT_LABELS) == {"low", "elevated", "high", "critical"}
    doc = _doc()
    doc["probit_recession_12m_pct"], doc["probit_category"] = 55.0, "critical"
    assert "55.0% — κρίσιμη." in mm.render_text(doc)


def test_crash_warning_follows_the_probit_category_and_carries_its_caveat():
    doc = _doc()
    assert "Προειδοποίηση μεγάλων πτώσεων: ανενεργή." in mm.render_text(doc)          # "low"
    for cat, pct in (("high", 40.0), ("critical", 60.0)):
        doc["probit_recession_12m_pct"], doc["probit_category"] = pct, cat
        text = mm.render_text(doc)
        assert "Προειδοποίηση μεγάλων πτώσεων: ΕΝΕΡΓΗ." in text and mm.WARNING_NOTE in text
    doc["probit_category"] = "elevated"                                                # 15-30%: not active
    assert "ανενεργή" in mm.render_text(doc)
    doc["probit_recession_12m_pct"] = doc["probit_category"] = None
    assert "Προειδοποίηση μεγάλων πτώσεων" not in mm.render_text(doc)


def test_greek_capitals_have_no_tonos():
    assert mm._upper("Κατάσταση δεδομένων") == "ΚΑΤΑΣΤΑΣΗ ΔΕΔΟΜΕΝΩΝ"


def test_subject():
    doc = _doc()
    assert mm.subject(doc) == "🌍 Macro Daily — 2026-12-09 — δεδομένα μόνο"
    assert mm.subject(doc, "Οι αποδόσεις\nυποχωρούν").endswith("— Οι αποδόσεις υποχωρούν")
    doc["data_quality"]["status"] = "degraded"
    assert mm.subject(doc).startswith("⚠️ ")


def test_missing_values_show_a_dash_and_are_listed():
    doc = _doc()
    doc["data_quality"] = {"status": "degraded", "stale": ["dxy"], "missing": ["oil"],
                           "fred": "no_api_key", "jumps": [{"series": "copper", "date": "2026-12-08"}]}
    for k in ("oil_wti_usd", "dxy", "ust_2y_pct"):
        doc["levels"][k] = doc["changes"][k] = doc["level_dates"][k] = None
    doc["ratios"]["gold_oil"] = {"value": None, "z": None, "pct": None}
    doc["vix_mean_reversion"] = None
    doc["probit_recession_12m_pct"] = doc["probit_category"] = None
    text = mm.render_text(doc)
    assert "Λείπουν: oil" in text and "dxy" in text and "FRED" in text and "copper 08/12" in text
    wti = next(l for l in text.splitlines() if l.startswith("WTI"))
    assert wti.split()[2:] == [mm.DASH] * 6
    assert "None" not in text and "nan" not in text
    assert "Δεν υπολογίζεται" in text
    mm.render_html(doc)


def test_hy_oas_shows_level_and_one_day_change_only():
    row = next(l for l in mm.render_text(_doc()).splitlines() if l.startswith("HY OAS"))
    assert row.split() == ["HY", "OAS", "*", "3.60%", "+1", "bp", "09/12"]


def test_model_view_is_marked_and_has_no_advice():
    text = mm.render_text(_doc())
    assert mm.MODEL_FOOTNOTE in text and "4 εβδομάδες προς late contraction" in text
    for word in ("allocation", "sector", "Overweight", "Underweight"):
        assert word.lower() not in text.lower()


def test_changes_section():
    doc = _doc()
    assert "Δεν υπάρχει προηγούμενο snapshot" in mm.render_text(doc)
    assert "Κανένα όριο" in mm.render_text(doc, prev_as_of="2026-12-08")
    doc["threshold_crossings_vs_prev_day"] = ["Ο VIX πέρασε πάνω από το 20: 19.0 → 20.7"]
    assert "• Ο VIX πέρασε" in mm.render_text(doc, prev_as_of="2026-12-08")


def test_commentary_is_optional_and_escaped():
    doc = _doc()
    assert "Χωρίς σχολιασμό σήμερα: timeout." in mm.render_text(doc, commentary_error="timeout")
    body = mm.render_html(doc, commentary={"summary": "<script>alert(1)</script>\n\nδεύτερη γραμμή",
                                           "rates": "<b>x</b>"})
    assert "<script>" not in body and "&lt;script&gt;" in body and "δεύτερη γραμμή" in body
    assert "&lt;b&gt;x&lt;/b&gt;" in body


def test_each_table_gets_its_comment_below_it_and_summary_comes_last():
    comments = {k: f"σχόλιο-{k}" for k in mm.TABLE_COMMENT_KEYS}
    comments.update(summary="η εικόνα", news="νέο", calendar="ημερολόγιο-x")
    text = mm.render_text(_doc(), commentary=comments)
    titles = {"rates": "Επιτόκια & καμπύλη", "commodities": "Πολύτιμα μέταλλα & εμπορεύματα",
              "ratios": "Λόγοι", "credit": "Credit, δολάριο, μεταβλητότητα",
              "equities": "Μετοχικοί δείκτες (ETF)", "economy": "Πραγματική οικονομία (ΗΠΑ)"}
    for key, title in titles.items():
        block = text[text.index(mm._upper(title)):].split("\n\n")[0]
        assert f"Claude: σχόλιο-{key}" in block
    assert text.index("η εικόνα") > text.index(mm.MODEL_FOOTNOTE)
    assert text.index("η εικόνα") < text.index("νέο") < text.index("ημερολόγιο-x")
    assert "Χωρίς σχολιασμό" not in text
    assert "SPY" in text and "QQQ" in text and "IWM" not in text


def test_rendering_does_not_modify_the_document():
    doc = _doc()
    before = copy.deepcopy(doc)
    mm.render_text(doc)
    mm.render_html(doc)
    assert doc == before
