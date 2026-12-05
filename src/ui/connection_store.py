"""
connection_store.py: model provider connections, their API keys and models.

Admins manage everything here from the Admin page; nothing needs the server.

Keys are encrypted with Fernet (AES-128-CBC + HMAC-SHA256, `cryptography`)
under a master key that lives only in the server environment
(GPT4YOUTH_SECRET_KEY). The database holds ciphertext and the last four
characters for display. Decrypted keys exist only in memory, for the call.

Keys set as MISTRAL_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY in .env are
imported once as connections that read the key from the environment, so
older setups keep working.

Tables (same SQLite file as the chats)
------
connections(id PK, name, type, base_url, key_enc, key_hint, key_source none|db|env,
            enabled, last_test_ok, last_test_at, last_test_msg,
            created_at, updated_at, updated_by)
connection_models(conn_id, model, label, enabled, max_tokens, temperature,
                  effort, PRIMARY KEY(conn_id, model))
settings['defaults'] = {"conn_id", "model", "helpers": "local"|"same",
                        "claude_fallbacks": bool}
"""

from __future__ import annotations

import os
import time
import uuid

from chat_store import _connect
import access_store as access
from src.engine import llm_providers as lp

LOCAL_ID = "local"
DEFAULTS_KEY = "defaults"


def _now() -> float:
    return time.time()


# --- encryption ------------------------------------------------------------------

def _fernet():
    raw = os.environ.get("GPT4YOUTH_SECRET_KEY", "").strip()
    if not raw:
        return None
    try:
        from cryptography.fernet import Fernet
        return Fernet(raw.encode())
    except Exception:
        return None


def can_store_keys() -> bool:
    return _fernet() is not None


def new_master_key() -> str:
    from cryptography.fernet import Fernet
    return Fernet.generate_key().decode()


def _encrypt(secret: str) -> str:
    f = _fernet()
    if f is None:
        raise RuntimeError("GPT4YOUTH_SECRET_KEY is missing or invalid on the server")
    return f.encrypt(secret.encode()).decode()


def _decrypt(token: str) -> str | None:
    f = _fernet()
    if f is None or not token:
        return None
    try:
        return f.decrypt(token.encode()).decode()
    except Exception:
        return None


def _hint(secret: str) -> str:
    return "…" + secret[-4:] if len(secret) >= 8 else "…"


# --- setup -------------------------------------------------------------------------

def init_connections(local_model: str) -> None:
    ts = _now()
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS connections (
                id            TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                type          TEXT NOT NULL,
                base_url      TEXT NOT NULL DEFAULT '',
                key_enc       TEXT,
                key_hint      TEXT,
                key_source    TEXT NOT NULL DEFAULT 'none',
                enabled       INTEGER NOT NULL DEFAULT 1,
                last_test_ok  INTEGER,
                last_test_at  REAL,
                last_test_msg TEXT,
                created_at    REAL NOT NULL,
                updated_at    REAL NOT NULL,
                updated_by    TEXT
            );
            CREATE TABLE IF NOT EXISTS connection_models (
                conn_id      TEXT NOT NULL,
                model        TEXT NOT NULL,
                label        TEXT,
                enabled      INTEGER NOT NULL DEFAULT 1,
                max_tokens   INTEGER,
                temperature  REAL,
                effort       TEXT,
                PRIMARY KEY (conn_id, model)
            );
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO connections (id, name, type, base_url, key_source, created_at, "
            "updated_at, updated_by) VALUES (?, 'Local (vLLM)', 'local', '', 'none', ?, ?, 'system')",
            (LOCAL_ID, ts, ts))
        conn.execute(
            "INSERT OR IGNORE INTO connection_models (conn_id, model, enabled) VALUES (?, ?, 1)",
            (LOCAL_ID, local_model))
        for t, env in lp.ENV_KEYS.items():
            if os.environ.get(env, "").strip():
                conn.execute(
                    "INSERT OR IGNORE INTO connections (id, name, type, base_url, key_hint, key_source, "
                    "created_at, updated_at, updated_by) VALUES (?, ?, ?, '', ?, 'env', ?, ?, 'server .env')",
                    (f"env-{t}", f"{lp.TYPES[t]['label']} (key from server .env)", t,
                     _hint(os.environ[env].strip()), ts, ts))


# --- connections ---------------------------------------------------------------------

def list_connections() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, name, type, base_url, key_hint, key_source, enabled, last_test_ok, "
            "last_test_at, last_test_msg, updated_at, updated_by FROM connections "
            "ORDER BY CASE id WHEN 'local' THEN 0 ELSE 1 END, created_at").fetchall()
    return [dict(r) for r in rows]


def get_connection(conn_id: str) -> dict | None:
    return next((c for c in list_connections() if c["id"] == conn_id), None)


def _secret(conn_id: str) -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT type, key_enc, key_source FROM connections WHERE id=?",
                           (conn_id,)).fetchone()
    if row is None:
        return None
    if row["key_source"] == "db":
        return _decrypt(row["key_enc"])
    if row["key_source"] == "env":
        return os.environ.get(lp.ENV_KEYS.get(row["type"], ""), "").strip() or None
    return None


def key_status(c: dict) -> str:
    if c["type"] == "local":
        return "no key needed"
    if c["key_source"] == "env":
        return f"key {c['key_hint']} from server .env" if _secret(c["id"]) else "key missing from server .env"
    if c["key_source"] == "db":
        return f"key {c['key_hint']}" if _secret(c["id"]) else \
            "key stored but cannot be decrypted (master key changed?)"
    return "no key"


def save_connection(actor: str, conn_id: str | None, name: str, type_: str, base_url: str,
                    new_key: str | None, enabled: bool) -> str:
    """Create or update. new_key None keeps the current key."""
    if type_ not in lp.TYPES:
        raise ValueError("Unknown connection type")
    ts = _now()
    name = (name or lp.TYPES[type_]["label"]).strip()[:80]
    base_url = (base_url or "").strip() if lp.TYPES[type_]["url_editable"] else ""
    with _connect() as conn:
        if conn_id is None:
            conn_id = uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO connections (id, name, type, base_url, key_source, enabled, created_at, "
                "updated_at, updated_by) VALUES (?, ?, ?, ?, 'none', ?, ?, ?, ?)",
                (conn_id, name, type_, base_url, int(enabled), ts, ts, actor))
            detail = f"added {type_} connection"
        else:
            conn.execute(
                "UPDATE connections SET name=?, base_url=?, enabled=?, updated_at=?, updated_by=? "
                "WHERE id=?", (name, base_url, int(enabled), ts, actor, conn_id))
            detail = "updated connection"
        if new_key:
            conn.execute(
                "UPDATE connections SET key_enc=?, key_hint=?, key_source='db', updated_at=? WHERE id=?",
                (_encrypt(new_key.strip()), _hint(new_key.strip()), ts, conn_id))
            detail += ", key set"
    access.audit(actor, "connection:save", name, detail)
    return conn_id


def remove_key(actor: str, conn_id: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE connections SET key_enc=NULL, key_hint=NULL, key_source='none', "
                     "updated_at=?, updated_by=? WHERE id=?", (_now(), actor, conn_id))
    access.audit(actor, "connection:key_removed", conn_id, "")


def delete_connection(actor: str, conn_id: str) -> str | None:
    if conn_id == LOCAL_ID:
        return "The local model connection cannot be removed."
    c = get_connection(conn_id)
    with _connect() as conn:
        conn.execute("DELETE FROM connection_models WHERE conn_id=?", (conn_id,))
        conn.execute("DELETE FROM connections WHERE id=?", (conn_id,))
    d = get_defaults()
    if d.get("conn_id") == conn_id:
        set_defaults(actor, {**d, "conn_id": LOCAL_ID, "model": None})
    access.audit(actor, "connection:delete", c["name"] if c else conn_id, "")
    return None


def record_test(conn_id: str, ok: bool, msg: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE connections SET last_test_ok=?, last_test_at=?, last_test_msg=? WHERE id=?",
                     (int(ok), _now(), msg[:300], conn_id))


# --- models ----------------------------------------------------------------------------

def list_models(conn_id: str, enabled_only: bool = False) -> list[dict]:
    q = "SELECT * FROM connection_models WHERE conn_id=?" + (" AND enabled=1" if enabled_only else "")
    with _connect() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY model", (conn_id,)).fetchall()]


def set_models(actor: str, conn_id: str, models: list[dict]) -> None:
    """Replace the model list of a connection. Each dict: model, label, enabled,
    max_tokens, temperature, effort."""
    with _connect() as conn:
        conn.execute("DELETE FROM connection_models WHERE conn_id=?", (conn_id,))
        for m in models:
            conn.execute(
                "INSERT INTO connection_models (conn_id, model, label, enabled, max_tokens, temperature, "
                "effort) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conn_id, m["model"], m.get("label") or None, int(bool(m.get("enabled", True))),
                 m.get("max_tokens"), m.get("temperature"), m.get("effort") or None))
    access.audit(actor, "connection:models", conn_id,
                 ", ".join(m["model"] for m in models if m.get("enabled", True))[:500])


def available_models() -> list[dict]:
    """Every enabled model on an enabled connection with a usable key."""
    out = []
    for c in list_connections():
        if not c["enabled"]:
            continue
        if lp.TYPES[c["type"]]["needs_key"] and not _secret(c["id"]):
            continue
        for m in list_models(c["id"], enabled_only=True):
            out.append({"conn_id": c["id"], "conn_name": c["name"], "type": c["type"], **m})
    return out


# --- defaults and resolution --------------------------------------------------------------

def get_defaults() -> dict:
    return access.get_setting(DEFAULTS_KEY, {}) or {}


def set_defaults(actor: str, d: dict) -> None:
    access.set_setting(DEFAULTS_KEY, d, actor)


def resolve(conn_id: str, model: str, base: dict) -> dict | None:
    """Full `llm` dict for a connection + model, with the decrypted key in
    memory. None if the connection or model is not usable."""
    c = get_connection(conn_id)
    if not c or not c["enabled"]:
        return None
    secret = _secret(conn_id)
    if lp.TYPES[c["type"]]["needs_key"] and not secret:
        return None
    m = next((x for x in list_models(conn_id, enabled_only=True) if x["model"] == model), None)
    if m is None:
        return None
    llm = {**base, "type": c["type"], "conn_id": c["id"], "conn_name": c["name"],
           "conn_rev": c["updated_at"], "base_url": c["base_url"], "api_key": secret, "model": model}
    if m.get("max_tokens"):
        llm["max_tokens"] = m["max_tokens"]
    llm["temperature"] = None if c["type"] == "anthropic" else \
        (m["temperature"] if m.get("temperature") is not None else base.get("temperature"))
    llm["effort"] = m.get("effort") or ""
    return llm


def current_llm(default_llm: dict) -> dict:
    """What answers users now: the admin's default if usable, else local."""
    d = get_defaults()
    base = {**default_llm, "helpers": d.get("helpers", "local"),
            "claude_fallbacks": d.get("claude_fallbacks", True)}
    if d.get("conn_id") and d.get("model"):
        llm = resolve(d["conn_id"], d["model"], base)
        if llm:
            return llm
    # no usable default: the local model, with its per-model settings (e.g. thinking)
    local = next((c for c in list_connections() if c["type"] == "local"), None)
    if local:
        llm = resolve(local["id"], base.get("model", ""), base)
        if llm:
            return llm
    return base
