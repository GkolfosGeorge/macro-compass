"""
7.5: the whole daily job with fake downloads, commentary and SMTP. Offline.
"""

import json
import smtplib

import pandas as pd
import pytest

import macro_claude as mc
import macro_daily as md
import macro_send as ms
from test_macro_mail import _doc

ENV = {"GMAIL_USER": "from@example.test", "GMAIL_APP_PASSWORD": "test-password",
       "ALERT_RECIPIENT": "to@example.test", "FRED_API_KEY": "test-fred-key"}
OK = mc.Commentary({"summary": "ήσυχη μέρα"}, {"headline": "Ήσυχη μέρα"}, None)


class _Outbox(list):
    def __call__(self, subject, text, html=None, env=None):
        self.append((subject, text, html))


def _collect(as_of="2026-12-09", generated="2026-12-10T05:00:00+00:00"):
    def fake(run_date, env):
        doc = _doc()
        doc.update(as_of=as_of, generated_at=generated)
        return doc
    return fake


def _run(tmp_path, env=None, collect=None, commentary=lambda d: OK, send=None, day="2026-12-10"):
    env = {**ENV, "MACRO_DATA_DIR": str(tmp_path), **(env or {})}
    outbox = _Outbox() if send is None else send
    code = md.run(env=env, run_date=pd.Timestamp(day), collect=collect or _collect(),
                  commentary=commentary, send=outbox)
    return code, outbox


def _log(tmp_path):
    path = tmp_path / "logs" / "macro_snapshots.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_normal_run_sends_stores_and_marks(tmp_path):
    marker = tmp_path / "sent"
    code, outbox = _run(tmp_path, env={"MACRO_SENT_MARKER": str(marker)})
    assert code == 0 and marker.exists()
    subject, text, html = outbox[0]
    assert subject.endswith("— Ήσυχη μέρα") and "ήσυχη μέρα" in text and "<table" in html
    assert (tmp_path / "snapshots" / "2026-12-09.json").exists()
    assert _log(tmp_path)[0]["claude"]["headline"] == "Ήσυχη μέρα"


def test_commentary_failure_still_sends(tmp_path):
    code, outbox = _run(tmp_path, commentary=lambda d: mc.Commentary(None, None, "timeout"))
    assert code == 0
    assert outbox[0][0].endswith("δεδομένα μόνο") and "Χωρίς σχολιασμό σήμερα: timeout." in outbox[0][1]
    assert _log(tmp_path)[0]["claude"] == {"error": "timeout"}


def test_weekend_run_does_not_rewrite_the_first_view(tmp_path):
    _run(tmp_path)
    first = _log(tmp_path)
    code, outbox = _run(tmp_path, collect=_collect(generated="2026-12-13T05:00:00+00:00"), day="2026-12-13")
    assert code == 0 and _log(tmp_path) == first
    assert "Δεν υπάρχει νέα συνεδρίαση" in outbox[0][1] and "Καμία νέα συνεδρίαση." in outbox[0][1]


def test_same_day_rerun_replaces_the_entry(tmp_path):
    _run(tmp_path)
    _, outbox = _run(tmp_path, collect=_collect(generated="2026-12-10T09:00:00+00:00"))
    assert [d["generated_at"][11:13] for d in _log(tmp_path)] == ["09"]
    assert "Δεν υπάρχει νέα συνεδρίαση" not in outbox[0][1]


def test_failed_load_sends_the_traceback_without_secrets(tmp_path, capsys):
    def boom(run_date, env):
        raise RuntimeError(f"bad key {env['FRED_API_KEY']}")

    code, outbox = _run(tmp_path, collect=boom)
    subject, text, _ = outbox[0]
    assert code == 1 and subject.startswith("⚠️") and "δεν έτρεξε" in subject
    assert "Traceback" in text and "RuntimeError" in text
    assert "test-fred-key" not in text + capsys.readouterr().out
    assert _log(tmp_path) == []


def test_storage_failure_still_sends_and_says_so(tmp_path):
    (tmp_path / "snapshots").write_text("a file where the folder should be", encoding="utf-8")
    code, outbox = _run(tmp_path)
    assert code == 0 and outbox[0][0].startswith("⚠️") and "δεν αποθηκεύτηκε" in outbox[0][1]


def test_dry_run_sends_and_stores_nothing(tmp_path, capsys):
    code, outbox = _run(tmp_path, env={"ALERT_DRY_RUN": "1"})
    assert code == 0 and outbox == [] and _log(tmp_path) == []
    assert "DRY RUN" in capsys.readouterr().out and not (tmp_path / "snapshots").exists()


def test_send_failure_gives_a_nonzero_exit_and_no_marker(tmp_path):
    def broken(*a, **k):
        raise OSError("no network")

    marker = tmp_path / "sent"
    code, _ = _run(tmp_path, env={"MACRO_SENT_MARKER": str(marker)}, send=broken)
    assert code == 1 and not marker.exists() and len(_log(tmp_path)) == 1


class _SMTP:
    sent, fail = [], []

    def __init__(self, host, port, timeout):
        assert (host, port) == ("smtp.mail.yahoo.com", 465)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, password):
        if _SMTP.fail:
            raise _SMTP.fail.pop(0)

    def send_message(self, msg):
        _SMTP.sent.append(msg)


def test_send_mail_builds_both_parts_and_retries():
    _SMTP.sent, _SMTP.fail = [], [OSError("reset")]
    ms.send_mail("θέμα", "κείμενο", "<p>x</p>", env=ENV, smtp=_SMTP, sleep=lambda s: None)
    msg = _SMTP.sent[0]
    assert msg["To"] == "to@example.test" and msg.is_multipart()
    assert [p.get_content_type() for p in msg.iter_parts()] == ["text/plain", "text/html"]


def test_send_mail_does_not_retry_a_bad_password_and_needs_its_variables():
    _SMTP.sent = []
    _SMTP.fail = [smtplib.SMTPAuthenticationError(535, b"no"), OSError("must not be reached")]
    with pytest.raises(smtplib.SMTPAuthenticationError):
        ms.send_mail("s", "t", env=ENV, smtp=_SMTP, sleep=lambda s: None)
    assert len(_SMTP.fail) == 1 and _SMTP.sent == []
    with pytest.raises(RuntimeError, match="ALERT_RECIPIENT"):
        ms.send_mail("s", "t", env={"GMAIL_USER": "a", "GMAIL_APP_PASSWORD": "b"}, smtp=_SMTP)
