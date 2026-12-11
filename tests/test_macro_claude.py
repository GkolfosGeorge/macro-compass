"""
7.4: prompt building, output parsing and failure handling. The CLI is never called.
"""

import subprocess

import pytest

import macro_claude as mc
import macro_mail as mm

DOC = {"as_of": "2026-12-09", "levels": {"vix": 20.7, "iwm": 270.0},
       "model_view_unvalidated": {"cycle_phase": "early_contraction"}}

OUTPUT = """Θα ψάξω τα νέα.
[[rates]]
Οι αποδόσεις **υποχώρησαν**.

### [[commodities]]
Πτώση στα μέταλλα.
[[summary]]
Συνολικά αμυντική εικόνα.
[[news]]
• 09/12 — κάτι (πηγή)

```json
{"headline": "Αμυντική\\nημέρα", "tone": "risk_off", "key_drivers": ["Fed"], "news_sources": ["https://example.com"]}
```
"""


class _Done:
    def __init__(self, code=0, out=OUTPUT, err=""):
        self.returncode, self.stdout, self.stderr = code, out, err


@pytest.fixture(autouse=True)
def _cli_present(monkeypatch):
    monkeypatch.setattr(mc.shutil, "which", lambda name: "claude")


def test_prompt_carries_the_data_but_not_the_model_view():
    prompt = mc.build_prompt(DOC)
    assert '"vix": 20.7' in prompt and "[[summary]]" in prompt
    assert "early_contraction" not in prompt and "model_view" not in prompt
    assert '"iwm"' not in prompt and DOC["levels"]["iwm"] == 270.0
    for key in mc.SECTION_KEYS:
        assert f"[[{key}]]" in prompt


def test_table_keys_match_the_mail():
    assert set(mm.TABLE_COMMENT_KEYS) | {"summary", "news", "calendar"} == set(mc.SECTION_KEYS)


def test_parse_splits_sections_and_removes_the_json_block():
    sections, meta = mc.parse_output(OUTPUT)
    assert set(sections) == {"rates", "commodities", "summary", "news"}
    assert sections["rates"] == "Οι αποδόσεις υποχώρησαν."
    assert "json" not in "".join(sections.values()) and "Θα ψάξω" not in "".join(sections.values())
    assert meta["headline"] == "Αμυντική ημέρα" and meta["tone"] == "risk_off"
    assert meta["prompt_version"] == "macro_prompt_v1"


def test_unformatted_output_is_kept_and_bad_json_is_ignored():
    sections, meta = mc.parse_output("Ελεύθερο κείμενο.\n```json\n{oops\n```")
    assert sections == {"summary": "Ελεύθερο κείμενο."} and meta is None
    _, meta = mc.parse_output('x\n```json\n{"tone": "panic", "headline": 3}\n```')
    assert meta["tone"] is None and meta["headline"] is None


def test_cli_is_locked_down(monkeypatch):
    seen = {}
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "test-value")
    monkeypatch.setenv("FRED_API_KEY", "test-value")

    def fake(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return _Done()

    result = mc.get_commentary(DOC, run=fake)
    assert result.error is None and result.sections["summary"]
    cmd = seen["cmd"]
    assert cmd[cmd.index("--tools") + 1] == "WebSearch"
    assert cmd[cmd.index("--allowedTools") + 1] == "WebSearch"
    assert "--strict-mcp-config" in cmd and "--safe-mode" in cmd
    assert not {"GMAIL_APP_PASSWORD", "FRED_API_KEY"} & set(seen["env"])
    assert seen["input"].startswith("#") and seen["timeout"] == mc.TIMEOUT_SECONDS


@pytest.mark.parametrize("behaviour, expected", [
    (lambda *a, **k: _Done(code=1, out="", err="auth failed"), "auth failed"),
    (lambda *a, **k: _Done(out="   "), "δεν επέστρεψε κείμενο"),
    (lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("claude", 600)), "ξεπέρασε"),
    (lambda *a, **k: (_ for _ in ()).throw(OSError("boom")), "boom"),
])
def test_every_failure_is_reported_not_raised(behaviour, expected):
    result = mc.get_commentary(DOC, run=behaviour)
    assert result.sections is None and expected in result.error


def test_missing_cli(monkeypatch):
    monkeypatch.setattr(mc.shutil, "which", lambda name: None)
    assert "claude CLI" in mc.get_commentary(DOC).error
