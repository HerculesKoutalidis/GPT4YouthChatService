"""
access_store.py: who may use the assistant, admin settings and usage records.

Sign-up stays open in Keycloak; access is gated here. Anyone who logs in gets
a `users` row with status 'pending' and sees a waiting page until an admin
approves them. Admins listed in the GPT4YOUTH_ADMINS environment variable
(comma-separated emails, set in the server .env) are always approved admins,
so the first admins never need the database to be edited by hand.

Same SQLite file as chat_store (GPT4YOUTH_DB_PATH), same per-operation
connection pattern.

Tables
------
users(user_id PK, status pending|approved|revoked, role user|editor|admin,
      created_at, last_seen, decided_by, decided_at, note)
settings(key PK, value JSON, updated_at, updated_by)
audit_log(id, ts, actor, action, target, detail)
usage_log(id, ts, user_id, conversation_id, provider, model,
          input_tokens, output_tokens, latency_ms, ok)
"""

from __future__ import annotations

import json
import os
import re
import time

from chat_store import _connect
import timefmt

STATUSES = ("pending", "approved", "revoked")
ROLES = ("user", "editor", "admin")  # editor: assistant settings only
LAST_SEEN_EVERY = 300  # seconds between last_seen writes for one user


def _now() -> float:
    return time.time()


def env_admins() -> set[str]:
    raw = os.environ.get("GPT4YOUTH_ADMINS", "")
    return {a.strip().lower() for a in raw.split(",") if a.strip()}


def init_access() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id     TEXT PRIMARY KEY,
                status      TEXT NOT NULL DEFAULT 'pending',
                role        TEXT NOT NULL DEFAULT 'user',
                created_at  REAL NOT NULL,
                last_seen   REAL,
                decided_by  TEXT,
                decided_at  REAL,
                note        TEXT
            );
            CREATE TABLE IF NOT EXISTS settings (
                key         TEXT PRIMARY KEY,
                value       TEXT NOT NULL,
                updated_at  REAL NOT NULL,
                updated_by  TEXT
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                ts      REAL NOT NULL,
                actor   TEXT NOT NULL,
                action  TEXT NOT NULL,
                target  TEXT,
                detail  TEXT
            );
            CREATE TABLE IF NOT EXISTS usage_log (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                ts               REAL NOT NULL,
                user_id          TEXT NOT NULL,
                conversation_id  TEXT,
                provider         TEXT,
                model            TEXT,
                input_tokens     INTEGER,
                output_tokens    INTEGER,
                latency_ms       INTEGER,
                ok               INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_log(ts);
            """
        )
        # People who already chatted before the gate existed are listed as
        # pending so admins can approve them with one click. 'dev_user' was the
        # old shared fallback identity, not a person.
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, status, role, created_at, last_seen, note) "
            "SELECT user_id, 'pending', 'user', MIN(created_at), MAX(updated_at), "
            "'used the assistant before access approval existed' "
            "FROM conversations WHERE user_id <> 'dev_user' GROUP BY user_id"
        )


# --- users -------------------------------------------------------------------

def ensure_user(user_id: str) -> dict:
    """Register a first visit, apply the env admin list, touch last_seen.
    Returns the user's row as a dict."""
    ts = _now()
    is_env_admin = user_id.lower() in env_admins()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            # pre-approved under a different letter case: take the sign-in spelling
            pre = conn.execute("SELECT user_id FROM users WHERE lower(user_id) = lower(?) "
                               "AND last_seen IS NULL", (user_id,)).fetchone()
            if pre:
                conn.execute("UPDATE users SET user_id = ? WHERE user_id = ?", (user_id, pre["user_id"]))
                row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is not None and row["last_seen"] is None:
            # first sign-in of a pre-approved address
            conn.execute("UPDATE users SET last_seen = ? WHERE user_id = ?", (ts, user_id))
            _audit(conn, user_id, "signup", user_id, f"first login, pre-approved ({row['status']})")
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (user_id, status, role, created_at, last_seen, note) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, "approved" if is_env_admin else "pending",
                 "admin" if is_env_admin else "user", ts, ts,
                 "admin from server config" if is_env_admin else "signed up"),
            )
            _audit(conn, user_id, "signup", user_id, "first login")
        else:
            if is_env_admin and (row["status"] != "approved" or row["role"] != "admin"):
                conn.execute(
                    "UPDATE users SET status='approved', role='admin', decided_by='server config', "
                    "decided_at=? WHERE user_id=?", (ts, user_id))
            if not row["last_seen"] or ts - row["last_seen"] > LAST_SEEN_EVERY:
                conn.execute("UPDATE users SET last_seen=? WHERE user_id=?", (ts, user_id))
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return dict(row)


def list_users() -> list[dict]:
    # Counts come from two grouped sub-queries, joined once, rather than two
    # sub-queries per user, so the list stays quick as people and messages grow.
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT u.*,
                   COALESCE(c.n, 0) AS conversations,
                   COALESCE(q.n, 0) AS questions
            FROM users u
            LEFT JOIN (SELECT user_id, COUNT(*) AS n FROM conversations GROUP BY user_id) c
                   ON c.user_id = u.user_id
            LEFT JOIN (SELECT c.user_id, COUNT(*) AS n
                         FROM messages m JOIN conversations c ON m.conversation_id = c.id
                        WHERE m.role = 'user' GROUP BY c.user_id) q
                   ON q.user_id = u.user_id
            ORDER BY CASE u.status WHEN 'pending' THEN 0 WHEN 'approved' THEN 1 ELSE 2 END,
                     u.created_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def count_pending() -> int:
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users WHERE status='pending'").fetchone()[0]


def set_status(target: str, status: str, actor: str) -> str | None:
    """Returns an error message, or None on success."""
    if status not in STATUSES:
        return "Unknown status."
    if target.lower() in env_admins() and status != "approved":
        return "This admin is set in the server configuration (GPT4YOUTH_ADMINS) and cannot be blocked here."
    if target == actor and status != "approved":
        return "You cannot remove your own access."
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET status=?, decided_by=?, decided_at=? WHERE user_id=?",
            (status, actor, _now(), target))
        if status != "approved":
            conn.execute("UPDATE users SET role='user' WHERE user_id=?", (target,))
        _audit(conn, actor, f"status:{status}", target, "")
    return None


def set_status_many(targets: list[str], status: str, actor: str) -> tuple[list[str], list[str]]:
    """Change several people at once. Returns (changed, error messages); people who
    already have that status are skipped silently."""
    done, errors = [], []
    with _connect() as conn:
        current = {r["user_id"]: r["status"] for r in conn.execute("SELECT user_id, status FROM users")}
    for t in dict.fromkeys(targets):
        if t not in current:
            errors.append(f"{t}: no such user.")
            continue
        if current[t] == status:
            continue
        err = set_status(t, status, actor)
        if err:
            errors.append(f"{t}: {err}")
        else:
            done.append(t)
    return done, errors


def set_role_many(targets: list[str], role: str, actor: str) -> tuple[list[str], list[str]]:
    done, errors = [], []
    with _connect() as conn:
        current = {r["user_id"]: r["role"] for r in conn.execute("SELECT user_id, role FROM users")}
    for t in dict.fromkeys(targets):
        if current.get(t) == role:
            continue
        err = set_role(t, role, actor)
        if err:
            errors.append(f"{t}: {err}")
        else:
            done.append(t)
    return done, errors


EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[A-Za-z]{2,}$")


def parse_emails(text: str) -> tuple[list[str], list[str]]:
    """Addresses from pasted text (one per line, or separated by commas,
    semicolons or spaces; "Name <a@b.org>" works too). Returns (valid, invalid),
    lower-cased, without duplicates, in the order given."""
    valid, invalid = [], []
    for part in re.split(r"[\s,;]+", re.sub(r"[<>\"'()]", " ", text or "")):
        p = part.strip().strip(".:").lower()
        if "@" not in p:
            continue  # empty, or a word of a display name
        target = valid if EMAIL_RE.match(p) else invalid
        if p not in valid and p not in invalid:
            target.append(p)
    return valid, invalid


def preapprove(emails: list[str], role: str, actor: str, note: str = "") -> dict:
    """Approve addresses before their first sign-in. New addresses get a row
    with no last_seen; pending or blocked users are approved. Returns lists:
    added, approved (already known, now approved), unchanged (already approved)."""
    if role not in ROLES:
        raise ValueError("Unknown role.")
    out = {"added": [], "approved": [], "unchanged": []}
    note = (note or "").strip()[:200]
    ts = _now()
    with _connect() as conn:
        for email in emails:
            row = conn.execute("SELECT * FROM users WHERE lower(user_id) = lower(?)", (email,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO users (user_id, status, role, created_at, last_seen, decided_by, "
                    "decided_at, note) VALUES (?, 'approved', ?, ?, NULL, ?, ?, ?)",
                    (email, role, ts, actor, ts, "pre-approved" + (f": {note}" if note else "")))
                _audit(conn, actor, "preapprove", email, f"role {role}" + (f"; {note}" if note else ""))
                out["added"].append(email)
            elif row["status"] != "approved":
                conn.execute("UPDATE users SET status='approved', decided_by=?, decided_at=? WHERE user_id=?",
                             (actor, ts, row["user_id"]))
                _audit(conn, actor, "status:approved", row["user_id"], "pre-approval list")
                out["approved"].append(row["user_id"])
            else:
                out["unchanged"].append(row["user_id"])
    return out


def remove_preapproval(target: str, actor: str) -> str | None:
    """Withdraw a pre-approval that has not been used yet."""
    with _connect() as conn:
        row = conn.execute("SELECT last_seen FROM users WHERE user_id=?", (target,)).fetchone()
        if row is None:
            return "No such user."
        if row["last_seen"] is not None:
            return "This person has already signed in. Block them instead."
        conn.execute("DELETE FROM users WHERE user_id=?", (target,))
        _audit(conn, actor, "preapprove:remove", target, "")
    return None


def set_role(target: str, role: str, actor: str) -> str | None:
    if role not in ROLES:
        return "Unknown role."
    if target.lower() in env_admins() and role != "admin":
        return "This admin is set in the server configuration (GPT4YOUTH_ADMINS) and cannot be demoted here."
    if target == actor and role != "admin":
        return "You cannot remove your own admin rights."
    with _connect() as conn:
        row = conn.execute("SELECT status FROM users WHERE user_id=?", (target,)).fetchone()
        if row is None:
            return "No such user."
        if role != "user" and row["status"] != "approved":
            return f"Approve the user before making them an {role}."
        conn.execute("UPDATE users SET role=? WHERE user_id=?", (role, target))
        _audit(conn, actor, f"role:{role}", target, "")
    return None


# --- settings ----------------------------------------------------------------

def get_setting(key: str, default=None):
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except ValueError:
        return default


def set_setting(key: str, value, actor: str) -> None:
    blob = json.dumps(value, sort_keys=True)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO settings (key, value, updated_at, updated_by) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
            "updated_at=excluded.updated_at, updated_by=excluded.updated_by",
            (key, blob, _now(), actor))
        _audit(conn, actor, f"setting:{key}", None, blob)


def setting_info(key: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT updated_at, updated_by FROM settings WHERE key=?", (key,)).fetchone()
    return dict(row) if row else None


# --- audit and usage -----------------------------------------------------------

def _audit(conn, actor, action, target, detail) -> None:
    conn.execute(
        "INSERT INTO audit_log (ts, actor, action, target, detail) VALUES (?, ?, ?, ?, ?)",
        (_now(), actor, action, target, detail))


def recent_audit(limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ts, actor, action, target, detail FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def audit_for(user_id: str, limit: int = 15) -> list[dict]:
    """Recent activity log entries about one person, or made by them."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ts, actor, action, target, detail FROM audit_log WHERE target = ? OR actor = ? "
            "ORDER BY id DESC LIMIT ?", (user_id, user_id, limit)).fetchall()
    return [dict(r) for r in rows]


def log_usage(user_id: str, conversation_id: str | None, meta: dict, ok: bool) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO usage_log (ts, user_id, conversation_id, provider, model, input_tokens, "
            "output_tokens, latency_ms, ok) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), user_id, conversation_id, meta.get("provider"), meta.get("model"),
             meta.get("input_tokens"), meta.get("output_tokens"), meta.get("latency_ms"),
             1 if ok else 0))


def usage_overview(days: int = 30) -> dict:
    since = _now() - days * 86400
    with _connect() as conn:
        users = {r["status"]: r["n"] for r in conn.execute(
            "SELECT status, COUNT(*) AS n FROM users GROUP BY status")}
        per_day = [dict(r) for r in conn.execute(
            "SELECT date(m.created_at + ?, 'unixepoch') AS day, COUNT(*) AS questions, "
            "COUNT(DISTINCT c.user_id) AS active_users "
            "FROM messages m JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.role = 'user' AND m.created_at >= ? GROUP BY day ORDER BY day",
            (timefmt.offset_seconds(), since))]
        per_model = [dict(r) for r in conn.execute(
            "SELECT provider, model, COUNT(*) AS answers, SUM(ok = 0) AS errors, "
            "SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, "
            "CAST(AVG(latency_ms) AS INTEGER) AS avg_latency_ms "
            "FROM usage_log WHERE ts >= ? GROUP BY provider, model ORDER BY answers DESC", (since,))]
        top_users = [dict(r) for r in conn.execute(
            "SELECT c.user_id, COUNT(*) AS questions, MAX(m.created_at) AS last_question "
            "FROM messages m JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.role = 'user' AND m.created_at >= ? GROUP BY c.user_id "
            "ORDER BY questions DESC LIMIT 20", (since,))]
        totals = dict(conn.execute(
            "SELECT (SELECT COUNT(*) FROM conversations) AS conversations, "
            "(SELECT COUNT(*) FROM messages WHERE role='user') AS questions").fetchone())
    return {"users": users, "per_day": per_day, "per_model": per_model,
            "top_users": top_users, "totals": totals}


def usage_rows(days: int = 30) -> list[dict]:
    """Every recorded answer in the period, newest first (for the CSV export)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ts, user_id, conversation_id, provider, model, input_tokens, output_tokens, "
            "latency_ms, ok FROM usage_log WHERE ts >= ? ORDER BY ts DESC",
            (_now() - days * 86400,)).fetchall()
    return [dict(r) for r in rows]


def audit(actor: str, action: str, target: str | None = None, detail: str = "") -> None:
    with _connect() as conn:
        _audit(conn, actor, action, target, detail)
