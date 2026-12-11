"""
Sends the mail through Yahoo SMTP. Standard library only, so that the workflow can
still report a failure when installing the dependencies is what failed.

Environment: GMAIL_USER, GMAIL_APP_PASSWORD, ALERT_RECIPIENT. The names say GMAIL for
consistency with the other project; the server is Yahoo.

Command line (failure notice from the workflow):
    python macro_send.py "message"
"""

import os
import smtplib
import sys
import time
from datetime import date
from email.message import EmailMessage

SMTP_HOST, SMTP_PORT = "smtp.mail.yahoo.com", 465
ATTEMPTS = 3
RETRY_SECONDS = 30


def send_mail(subject: str, text: str, html: str = None, env=None,
              smtp=smtplib.SMTP_SSL, sleep=time.sleep) -> None:
    """Raises if the mail could not be sent."""
    env = os.environ if env is None else env
    missing = [k for k in ("GMAIL_USER", "GMAIL_APP_PASSWORD", "ALERT_RECIPIENT") if not env.get(k)]
    if missing:
        raise RuntimeError("missing environment variables: " + ", ".join(missing))

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = env["GMAIL_USER"]
    msg["To"] = env["ALERT_RECIPIENT"]
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")

    for attempt in range(1, ATTEMPTS + 1):
        try:
            with smtp(SMTP_HOST, SMTP_PORT, timeout=60) as server:
                server.login(env["GMAIL_USER"], env["GMAIL_APP_PASSWORD"])
                server.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise                       # wrong password: retrying only gets the account blocked
        except (smtplib.SMTPException, OSError):
            if attempt == ATTEMPTS:
                raise
            sleep(RETRY_SECONDS)


if __name__ == "__main__":
    send_mail(f"⚠️ 🌍 Macro Daily — {date.today():%Y-%m-%d} — δεν έτρεξε",
              sys.argv[1] if len(sys.argv) > 1 else "Το workflow απέτυχε.")
