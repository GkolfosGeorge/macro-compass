"""
Commentary for the daily mail, from the Claude Code CLI (`claude -p`).

The CLI authenticates with CLAUDE_CODE_OAUTH_TOKEN (or the local login) and may use
only WebSearch. Every failure returns an error message instead of raising: the mail
is then sent without commentary, never not sent.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

PROMPT_VERSION = "macro_prompt_v1"
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / f"{PROMPT_VERSION}.md"

ALLOWED_TOOLS = "WebSearch"
TIMEOUT_SECONDS = 600

SECTION_KEYS = ("rates", "commodities", "ratios", "credit", "equities", "economy",
                "summary", "news", "calendar")
TONES = ("risk_on", "neutral", "risk_off")

# Secrets the CLI has no use for are not passed to it.
_WITHHELD_ENV = ("FRED_API_KEY", "GMAIL_USER", "GMAIL_APP_PASSWORD", "ALERT_RECIPIENT")

_MARKER = re.compile(r"^[ \t#*]*\[\[(\w+)\]\][ \t*:]*$", re.MULTILINE)
_JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.DOTALL)


class Commentary(NamedTuple):
    sections: Optional[dict]   # key -> text, keys from SECTION_KEYS
    meta: Optional[dict]       # headline, tone, key_drivers, news_sources
    error: Optional[str]       # why there is no commentary


def build_prompt(doc: dict) -> str:
    """Instructions plus the day's numbers. The unvalidated model view is left out,
    so the commentary rests on the data and not on the phase label."""
    data = {k: v for k, v in doc.items() if k != "model_view_unvalidated"}
    for part in ("levels", "level_dates", "changes"):     # IWM is logged, not mailed
        if part in data:
            data[part] = {k: v for k, v in data[part].items() if k != "iwm"}
    return (PROMPT_PATH.read_text(encoding="utf-8")
            + "\n## Τα δεδομένα της ημέρας\n\n```json\n"
            + json.dumps(data, ensure_ascii=False) + "\n```\n")


def _parse_meta(raw: str) -> Optional[dict]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    def strings(x):
        return [i for i in x if isinstance(i, str)] if isinstance(x, list) else []

    headline = data.get("headline")
    return {
        "headline": " ".join(headline.split())[:90] if isinstance(headline, str) else None,
        "tone": data.get("tone") if data.get("tone") in TONES else None,
        "key_drivers": strings(data.get("key_drivers")),
        "news_sources": strings(data.get("news_sources")),
        "prompt_version": PROMPT_VERSION,
    }


def parse_output(text: str) -> tuple:
    """(sections, meta). Text that does not follow the format is kept as the summary."""
    meta = None
    blocks = list(_JSON_BLOCK.finditer(text))
    if blocks:
        last = blocks[-1]
        meta = _parse_meta(last.group(1))
        text = text[:last.start()] + text[last.end():]
    text = text.replace("**", "").strip()

    sections: dict = {}
    marks = list(_MARKER.finditer(text))
    if not marks:
        if text:
            sections["summary"] = text
        return sections, meta
    extra = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end].strip()
        key = m.group(1).lower()
        if not body:
            continue
        if key in SECTION_KEYS:
            sections[key] = body
        else:
            extra.append(body)
    if extra:
        sections["summary"] = "\n".join(filter(None, [sections.get("summary"), *extra]))
    return sections, meta


def get_commentary(doc: dict, run=subprocess.run, timeout: int = TIMEOUT_SECONDS) -> Commentary:
    try:
        exe = shutil.which("claude")
        if exe is None:
            return Commentary(None, None, "δεν βρέθηκε το claude CLI")
        cmd = [exe, "-p",
               "--tools", ALLOWED_TOOLS, "--allowedTools", ALLOWED_TOOLS,
               "--safe-mode",            # no CLAUDE.md, hooks, plugins or skills
               "--strict-mcp-config",    # no MCP servers
               "--no-session-persistence"]
        env = {k: v for k, v in os.environ.items() if k not in _WITHHELD_ENV}
        with tempfile.TemporaryDirectory() as empty:      # nothing of the repo in reach
            done = run(cmd, input=build_prompt(doc), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout, cwd=empty, env=env)
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "").strip().replace("\n", " ")[-200:]
            return Commentary(None, None, f"το claude απέτυχε (exit {done.returncode}) {detail}".strip())
        sections, meta = parse_output(done.stdout or "")
        if not sections:
            return Commentary(None, meta, "το claude δεν επέστρεψε κείμενο")
        return Commentary(sections, meta, None)
    except subprocess.TimeoutExpired:
        return Commentary(None, None, f"το claude ξεπέρασε τα {timeout} δευτερόλεπτα")
    except Exception as exc:          # the mail must go out whatever happens here
        return Commentary(None, None, f"{type(exc).__name__}: {exc}")
