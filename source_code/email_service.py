"""Safe SMTP email helper with HTML formatting and graceful error reporting."""

from __future__ import annotations

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Tuple


def build_shortlist_html(candidate_name: str, role_title: str = "", custom_body: str = "") -> str:
    safe_name = candidate_name.strip() or "Candidate"
    role_line = f" for the <strong>{role_title.strip()}</strong> role" if role_title.strip() else ""
    body_text = custom_body.strip() or (
        f"Congratulations! You have been shortlisted for the next round in our hiring process{role_line}. "
        "Our team will contact you shortly with screening round details."
    )
    return f"""
<html>
  <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #222; background-color: #ffffff; padding: 16px; margin: 0; border-radius: 6px;">
    <p>Dear {safe_name},</p>
    <p>{body_text}</p>
    <p>Best Regards,<br/><strong>HireLens AI</strong></p>
  </body>
</html>
""".strip()


def send_shortlist_email(
    sender_email: str,
    app_password: str,
    recipient_email: str,
    candidate_name: str,
    subject: str = "Congratulations! You have been shortlisted",
    role_title: str = "",
    custom_body: str = "",
    smtp_host: str = "smtp.gmail.com",
    smtp_port: int = 587,
) -> Tuple[bool, str]:
    """Send a single shortlist email via SMTP. Returns (success, status_message)."""
    if not sender_email or not app_password:
        return False, "Missing SMTP email or App Password."
    if not recipient_email or "@" not in recipient_email:
        return False, f"Invalid recipient email: '{recipient_email}'"

    msg = MIMEMultipart("alternative")
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Subject"] = subject

    html_content = build_shortlist_html(candidate_name, role_title=role_title, custom_body=custom_body)
    msg.attach(MIMEText(html_content, "html"))

    server = None
    try:
        server = smtplib.SMTP(smtp_host, smtp_port, timeout=20)
        server.starttls()
        server.login(sender_email, app_password)
        server.sendmail(sender_email, recipient_email, msg.as_string())
        return True, f"Sent to {candidate_name} <{recipient_email}>"
    except Exception as exc:
        return False, f"Failed for {recipient_email}: {exc}"
    finally:
        if server is not None:
            try:
                server.quit()
            except Exception:
                pass
