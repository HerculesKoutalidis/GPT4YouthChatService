"""
retention.py: deletes old data once a day, as the privacy notice promises.

Does nothing unless GPT4YOUTH_RETENTION=on, so the code can be live before the
notice is. Periods:

- usage records and the audit log: deleted after 24 months.
- accounts with no sign-in for 24 months: deleted with their conversations, but
  only if a warning email was accepted by the mail server at least 30 days ago.
  No email, no deletion. Signing in at any time cancels it. Admins named in
  GPT4YOUTH_ADMINS are never deleted.
- conversations whose owner has no account row: deleted 24 months after the last
  message.
- ratings: kept until the service closes. When an account is deleted its ratings
  stay, without the email address.

- sign-in accounts in Keycloak with no account here (deleted above, or the person
  never opened the assistant): deleted once they are 24 months old. Only if
  GPT4YOUTH_KC_CLIENT_ID and GPT4YOUTH_KC_CLIENT_SECRET are set.

Not touched here: backup files.

Also used by the admin pages: delete_account_now() (an admin deletes an account at
once, for example on an erasure request) and notify_approved() (email to people
whose account was just approved).

Settings: GPT4YOUTH_RETENTION (on), GPT4YOUTH_SMTP_HOST, GPT4YOUTH_SMTP_PORT (25),
GPT4YOUTH_MAIL_FROM, GPT4YOUTH_KC_CLIENT_ID, GPT4YOUTH_KC_CLIENT_SECRET (a client of
the GPT4YOUTH realm whose service account has the manage-users role).
Dry run, changes nothing: python src/ui/retention.py
"""

from __future__ import annotations

import json
import os
import smtplib
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.request
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

import access_store as access
from chat_store import _connect

DAY = 86400
KEEP_DAYS = 731        # 24 months, never early in a leap year
WARN_DAYS = 30         # notice between the warning and the deletion
APP_URL = "https://gpt4youth.gpu.epu.ntua.gr"
DELETED = "deleted account"
KC = "https://keycloak.toolbox.epu.ntua.gr"
KC_REALM = "GPT4YOUTH"  # Keycloak is shared: never any other realm


def enabled() -> bool:
    return os.environ.get("GPT4YOUTH_RETENTION", "").strip().lower() == "on"


def init_retention() -> None:
    with _connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS retention_warnings ("
                     "user_id TEXT PRIMARY KEY, warned_at REAL NOT NULL)")


def _last_visit(row) -> float:
    return row["last_seen"] or row["created_at"]


def plan(now: float | None = None) -> dict:
    """What a run would do now: users to warn, users to delete, counts. Read only."""
    now = now or time.time()
    admins = access.env_admins()
    warn, delete = [], []
    with _connect() as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='retention_warnings'").fetchone()
        warned = {r["user_id"]: r["warned_at"] for r in conn.execute(
            "SELECT user_id, warned_at FROM retention_warnings")} if has_table else {}
        for r in conn.execute("SELECT user_id, created_at, last_seen FROM users"):
            uid, seen = r["user_id"], _last_visit(r)
            if uid.lower() in admins or now - seen < (KEEP_DAYS - WARN_DAYS) * DAY:
                continue
            at = warned.get(uid)
            if at is None or at <= seen:  # never warned, or came back since
                warn.append(uid)
            elif now - seen >= KEEP_DAYS * DAY and now - at >= WARN_DAYS * DAY:
                delete.append(uid)
        old = now - KEEP_DAYS * DAY
        usage = conn.execute("SELECT COUNT(*) FROM usage_log WHERE ts < ?", (old,)).fetchone()[0]
        ownerless = conn.execute(
            "SELECT COUNT(*) FROM conversations WHERE updated_at < ? AND "
            "user_id NOT IN (SELECT user_id FROM users)", (old,)).fetchone()[0]
        audit = conn.execute("SELECT COUNT(*) FROM audit_log WHERE ts < ?", (old,)).fetchone()[0]
    return {"warn": warn, "delete": delete, "usage_records": usage,
            "ownerless_conversations": ownerless, "audit_entries": audit}


def _send(to: str, subject: str, body: str) -> None:
    """Raises if the mail server does not accept the message."""
    host = os.environ.get("GPT4YOUTH_SMTP_HOST", "")
    sender = os.environ.get("GPT4YOUTH_MAIL_FROM", "")
    if not host or not sender:
        raise RuntimeError("GPT4YOUTH_SMTP_HOST or GPT4YOUTH_MAIL_FROM is not set")
    m = EmailMessage()
    m["From"], m["To"] = f"GPT4YOUTH AI <{sender}>", to
    m["Subject"] = subject
    m["Date"] = formatdate(localtime=True)
    m["Message-ID"] = make_msgid(domain=sender.split("@")[-1])
    m.set_content(body)
    # IPv4 only: the mail server recognises this server by its IPv4 address.
    ip = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    s = smtplib.SMTP(timeout=30)
    s._host = host  # the name starttls() checks against the server's certificate
    s.connect(ip, int(os.environ.get("GPT4YOUTH_SMTP_PORT") or 25))
    try:
        s.starttls(context=ssl.create_default_context())
        s.send_message(m)
    finally:
        s.close()


def send_warning(to: str) -> None:
    """Raises if the mail server does not accept the message."""
    _send(to, "Your GPT4Youth account will be deleted",
          "Hello,\n\n"
          "You have not signed in to the GPT4Youth Assistant for almost two years. Accounts that "
          "are not used for 24 months are deleted together with their conversations. Yours will be "
          f"deleted once that time has passed, and no sooner than {WARN_DAYS} days after this email.\n\n"
          f"To keep your account, sign in once: {APP_URL}\n\n"
          "If you no longer need it, you do not have to do anything.\n\n"
          "The GPT4Youth team\n")


def send_approved(to: str) -> None:
    """Raises if the mail server does not accept the message."""
    _send(to, "You can now use the GPT4Youth Assistant",
          "Hello,\n\n"
          f"Your account ({to}) has been approved, so you can now use the GPT4Youth Assistant: "
          f"{APP_URL}\n\n"
          "Sign in the same way as before. If the page still says your account is waiting, "
          "reload it.\n\n"
          "This is an automatic message. To contact the GPT4Youth team, see the Help page "
          "in the assistant.\n\n"
          "The GPT4Youth team\n")


def notify_approved(user_ids: list[str], actor: str, send=send_approved) -> threading.Thread | None:
    """Tell newly approved people by email, in the background so the admin page does
    not wait for the mail server. Each result goes to the activity log. Nothing is sent
    when the mail settings are missing."""
    if not (os.environ.get("GPT4YOUTH_SMTP_HOST") and os.environ.get("GPT4YOUTH_MAIL_FROM")):
        return None

    def work():
        for uid in user_ids:
            try:
                send(uid)
                access.audit(actor, "email:approved", uid, "sent")
            except Exception as e:
                access.audit(actor, "email:approved", uid, f"failed: {type(e).__name__}")

    t = threading.Thread(target=work, name="g4y-approved-mail", daemon=True)
    t.start()
    return t


def _delete_rows(conn, user_id: str) -> None:
    conn.execute("DELETE FROM conversations WHERE user_id=?", (user_id,))  # messages cascade
    conn.execute("DELETE FROM usage_log WHERE user_id=?", (user_id,))
    conn.execute("UPDATE feedback SET user_id=? WHERE user_id=?", (DELETED, user_id))
    conn.execute("DELETE FROM retention_warnings WHERE user_id=?", (user_id,))
    conn.execute("DELETE FROM users WHERE user_id=?", (user_id,))


def delete_account(user_id: str, now: float | None = None) -> bool:
    """Delete one account and its conversations, unless it was used in the meantime."""
    now = now or time.time()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        r = conn.execute("SELECT created_at, last_seen FROM users WHERE user_id=?",
                         (user_id,)).fetchone()
        if r is None or now - _last_visit(r) < KEEP_DAYS * DAY:
            return False
        _delete_rows(conn, user_id)
    return True


def delete_account_now(user_id: str, actor: str, connect_kc=None) -> tuple[str, str]:
    """An admin's deletion, for example on an erasure request: the account, its
    conversations and usage records now, then its Keycloak sign-in account.
    Returns (message kind, message) for the admin page."""
    if user_id.lower() in access.env_admins():
        return "error", "This admin is set in the server configuration and cannot be deleted here."
    if user_id == actor:
        return "error", "You cannot delete your own account."
    init_retention()
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone() is None:
            return "error", f"{user_id}: no such user."
        _delete_rows(conn, user_id)
    sign_in = "sign-in account not removed: Keycloak is not set up here"
    try:
        kc = (connect_kc or keycloak)()
        if kc:
            ids = kc.find(user_id)
            for kc_id in ids:
                kc.delete(kc_id)
            sign_in = "sign-in account removed" if ids else "no sign-in account found"
    except Exception as e:  # the app data is gone; the daily job removes the sign-in in time
        sign_in = f"sign-in account not removed ({type(e).__name__})"
    access.audit(actor, "account:delete", user_id, f"conversations and usage records deleted, {sign_in}")
    kind = "success" if sign_in in ("sign-in account removed", "no sign-in account found") else "warning"
    return kind, f"Deleted {user_id}: account, conversations and usage records; {sign_in}."


class Keycloak:
    """The sign-in accounts of our realm."""

    def __init__(self, client_id: str, secret: str):
        body = urllib.parse.urlencode({"grant_type": "client_credentials",
                                       "client_id": client_id, "client_secret": secret}).encode()
        with urllib.request.urlopen(f"{KC}/realms/{KC_REALM}/protocol/openid-connect/token",
                                    body, timeout=30) as r:
            self._token = json.load(r)["access_token"]

    def _call(self, path: str, method: str = "GET"):
        req = urllib.request.Request(f"{KC}/admin/realms/{KC_REALM}/users{path}", method=method,
                                     headers={"Authorization": f"Bearer {self._token}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read() or b"null")

    def users(self) -> list[dict]:
        out = []
        while page := self._call(f"?first={len(out)}&max=100"):
            out += page
        return out

    def find(self, email: str) -> list[str]:
        """Ids of the sign-in accounts with this email or username (exact, any case)."""
        e = email.strip().lower()
        out = []
        for field in ("email", "username"):
            for u in self._call(f"?{field}={urllib.parse.quote(e)}&exact=true") or []:
                name = str(u.get("username") or "")
                if (str(u.get(field) or "").lower() == e and not name.startswith("service-account-")
                        and u["id"] not in out):
                    out.append(u["id"])
        return out

    def delete(self, kc_id: str) -> None:
        self._call("/" + urllib.parse.quote(kc_id, safe=""), "DELETE")


def keycloak() -> Keycloak | None:
    """None when it is not set up."""
    client_id = os.environ.get("GPT4YOUTH_KC_CLIENT_ID", "").strip()
    secret = os.environ.get("GPT4YOUTH_KC_CLIENT_SECRET", "").strip()
    return Keycloak(client_id, secret) if client_id and secret else None


def unused_sign_ins(kc, now: float) -> list[str]:
    """Keycloak ids of accounts that are 24 months old and unknown to the assistant."""
    with _connect() as conn:
        known = {r["user_id"].lower() for r in conn.execute("SELECT user_id FROM users")}
    if not known:  # an empty or wrong database must not empty Keycloak
        return []
    known |= set(access.env_admins())
    out = []
    for u in kc.users():
        names = {str(u.get(k) or "").lower() for k in ("id", "username", "email")}
        created = u.get("createdTimestamp")  # milliseconds
        old = created and now - created / 1000 >= KEEP_DAYS * DAY
        service = str(u.get("username") or "").startswith("service-account-")
        if old and not service and not names & known:
            out.append(u["id"])
    return out


def run(now: float | None = None, send=send_warning, connect_kc=keycloak) -> dict:
    now = now or time.time()
    init_retention()
    p = plan(now)
    done = {"warned": 0, "mail_failed": 0, "deleted": 0}
    for uid in p["warn"]:
        try:
            send(uid)
        except Exception as e:  # tried again tomorrow; without a warning nothing is deleted
            done["mail_failed"] += 1
            print(f"retention: warning email failed: {type(e).__name__}", flush=True)
            continue
        with _connect() as conn:
            conn.execute("INSERT INTO retention_warnings (user_id, warned_at) VALUES (?, ?) "
                         "ON CONFLICT(user_id) DO UPDATE SET warned_at=excluded.warned_at",
                         (uid, now))
        done["warned"] += 1
    for uid in p["delete"]:
        done["deleted"] += delete_account(uid, now)
    old = now - KEEP_DAYS * DAY
    with _connect() as conn:
        done["usage_records"] = conn.execute("DELETE FROM usage_log WHERE ts < ?", (old,)).rowcount
        done["ownerless_conversations"] = conn.execute(
            "DELETE FROM conversations WHERE updated_at < ? AND "
            "user_id NOT IN (SELECT user_id FROM users)", (old,)).rowcount
        done["audit_entries"] = conn.execute("DELETE FROM audit_log WHERE ts < ?", (old,)).rowcount
    try:
        kc = connect_kc()
        for kc_id in unused_sign_ins(kc, now) if kc else []:
            kc.delete(kc_id)
            done["sign_in_accounts"] = done.get("sign_in_accounts", 0) + 1
    except Exception as e:  # the rest is done; what is left is tried again tomorrow
        done["keycloak_failed"] = 1
        print(f"retention: Keycloak failed: {type(e).__name__}", flush=True)
    if any(done.values()):
        access.audit("clean-up job", "retention", None,
                     ", ".join(f"{k}: {v}" for k, v in done.items() if v))
    return done


_lock = threading.Lock()
_thread: threading.Thread | None = None


def _loop() -> None:
    while True:
        try:
            run()
        except Exception as e:  # keep going: the next run is tomorrow
            print(f"retention: run failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(DAY)


def start_worker() -> None:
    """Start the daily job of this process (idempotent). Does nothing unless switched on."""
    global _thread
    if not enabled():
        return
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_loop, name="g4y-retention", daemon=True)
            _thread.start()


if __name__ == "__main__":
    p = plan()
    print({"switched_on": enabled(), "to_warn": len(p["warn"]), "to_delete": len(p["delete"]),
           "usage_records": p["usage_records"],
           "ownerless_conversations": p["ownerless_conversations"],
           "audit_entries": p["audit_entries"]})
    kc = keycloak()
    print({"keycloak": "not set up"} if kc is None else
          {"sign_in_accounts_seen": len(kc.users()),
           "sign_in_accounts_to_delete": len(unused_sign_ins(kc, time.time()))})
