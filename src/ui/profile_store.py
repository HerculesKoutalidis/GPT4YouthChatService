"""
profile_store.py: versions of the assistant's instructions and search settings.

Admins and editors change these on the Admin page. Every save is a new,
numbered version; one version is live. Publishing an older version is the
rollback. config.yaml and the defaults in rag_engine.py are the factory
settings that version 1 is seeded from.

Tables (same SQLite file as the chats)
------
profile_versions(id PK, created_at, created_by, note, data JSON)
settings['live_profile'] = {"version": id}   (via access_store)
"""

from __future__ import annotations

import difflib
import json
import time

from chat_store import _connect
import access_store as access

LIVE_KEY = "live_profile"

# field -> (label, kind, min, max, help). Order = order on the page.
TEXT_FIELDS = {
    "system_instructions": (
        "Assistant instructions",
        "Who the assistant is, its scope, rules, safety replies and answer structure. "
        "Sent as the system prompt with every question."),
    "answer_guidance": (
        "Guidance around each question",
        "Wrapped around every question. Must contain {material} (the retrieved passages) "
        "and {question} (what the user asked)."),
    "rewrite_instructions": (
        "Search query rewriting",
        "Turns a follow-up like \"yes, the second one\" into a full search query."),
    "title_instructions": (
        "Chat titles",
        "Writes the short title shown in each user's list of conversations."),
}
NUMBER_FIELDS = {
    "max_parents": ("Sections sent with each answer", 1, 12,
                    "How many document sections the model reads per answer. More gives "
                    "broader answers but slower, costlier calls."),
    "max_parents_per_doc": ("Most sections from one document", 1, 6,
                            "Stops one long manual from filling every slot."),
    "max_history": ("Conversation memory (question and answer pairs)", 1, 30,
                    "How many earlier turns the model sees."),
    "retrieve_top_k": ("Candidates from meaning search", 5, 200,
                       "Passages found by semantic (embedding) search before reranking."),
    "sparse_top_k": ("Candidates from keyword search", 5, 200,
                     "Passages found by keyword (BM25) search before reranking."),
    "hybrid_top_k": ("Candidates sent to the reranker", 5, 200,
                     "The merged list the reranker orders."),
    "rewrite_max_tokens": ("Query rewrite length limit (tokens)", 20, 400, ""),
}
SWITCH_FIELDS = {
    "use_sparse": ("Keyword search alongside meaning search (hybrid)", ""),
    "use_reranker": ("Rerank candidates with the reranker model", ""),
    "use_query_rewrite": ("Rewrite follow-up questions before searching", ""),
    "guard_page_refs": ("Remove page numbers the sources do not cover",
                        "Deletes page references in an answer, such as \"p.156\", that fall outside the "
                        "pages of the sections the model was given. The sources list is not affected."),
}
FIELDS = list(TEXT_FIELDS) + list(NUMBER_FIELDS) + list(SWITCH_FIELDS)


def _now() -> float:
    return time.time()


def init_profiles(factory: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profile_versions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at  REAL NOT NULL,
                created_by  TEXT NOT NULL,
                note        TEXT,
                data        TEXT NOT NULL
            )
            """)
        if conn.execute("SELECT COUNT(*) FROM profile_versions").fetchone()[0] == 0:
            conn.execute(
                "INSERT INTO profile_versions (created_at, created_by, note, data) VALUES (?, ?, ?, ?)",
                (_now(), "system", "Factory settings from config.yaml",
                 json.dumps(_clean(factory, factory))))
    if not access.get_setting(LIVE_KEY):
        access.set_setting(LIVE_KEY, {"version": 1}, "system")


def validate(data: dict) -> list[str]:
    """Problems that block saving. Empty list = fine."""
    errs = []
    if not (data.get("system_instructions") or "").strip():
        errs.append("The assistant instructions cannot be empty.")
    g = data.get("answer_guidance") or ""
    for ph in ("{material}", "{question}"):
        if ph not in g:
            errs.append(f"The guidance around each question must contain {ph}.")
    for f in ("rewrite_instructions", "title_instructions"):
        if not (data.get(f) or "").strip():
            errs.append(f"{TEXT_FIELDS[f][0]} cannot be empty.")
    for f, (label, lo, hi, _) in NUMBER_FIELDS.items():
        v = data.get(f)
        if not isinstance(v, int) or not lo <= v <= hi:
            errs.append(f"{label} must be a whole number from {lo} to {hi}.")
    if isinstance(data.get("max_parents_per_doc"), int) and isinstance(data.get("max_parents"), int) \
            and data["max_parents_per_doc"] > data["max_parents"]:
        errs.append("Most sections from one document cannot exceed the sections per answer.")
    return errs


def _clean(data: dict, factory: dict) -> dict:
    out = {}
    for f in FIELDS:
        v = data.get(f, factory.get(f))
        if f in NUMBER_FIELDS:
            v = int(v)
        elif f in SWITCH_FIELDS:
            v = bool(v)
        else:
            v = str(v).replace("\r\n", "\n")
        out[f] = v
    return out


def list_versions() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, created_at, created_by, note FROM profile_versions ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def get_version(vid: int) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT data FROM profile_versions WHERE id=?", (vid,)).fetchone()
    return json.loads(row["data"]) if row else None


def live_id() -> int:
    return int((access.get_setting(LIVE_KEY) or {}).get("version") or 1)


def live(factory: dict) -> dict:
    """The published settings, falling back to the factory ones."""
    return {**factory, **(get_version(live_id()) or {})}


def save_version(actor: str, data: dict, note: str, factory: dict) -> tuple[int | None, list[str]]:
    data = _clean(data, factory)
    errs = validate(data)
    if errs:
        return None, errs
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO profile_versions (created_at, created_by, note, data) VALUES (?, ?, ?, ?)",
            (_now(), actor, (note or "").strip()[:200], json.dumps(data)))
        vid = cur.lastrowid
    access.audit(actor, "assistant:save", f"version {vid}", (note or "")[:200])
    return vid, []


def publish(actor: str, vid: int) -> str | None:
    if get_version(vid) is None:
        return "No such version."
    before = live_id()
    access.set_setting(LIVE_KEY, {"version": vid}, actor)
    access.audit(actor, "assistant:publish", f"version {vid}", f"was version {before}")
    return None


def diff(a: dict, b: dict) -> list[tuple[str, str]]:
    """(label, change) for each field that differs from a to b."""
    out = []
    labels = {**{k: v[0] for k, v in TEXT_FIELDS.items()},
              **{k: v[0] for k, v in NUMBER_FIELDS.items()},
              **{k: v[0] for k, v in SWITCH_FIELDS.items()}}
    for f in FIELDS:
        if a.get(f) == b.get(f):
            continue
        if f in TEXT_FIELDS:
            d = "\n".join(difflib.unified_diff(
                str(a.get(f, "")).splitlines(), str(b.get(f, "")).splitlines(),
                lineterm="", n=1))
            out.append((labels[f], d))
        else:
            out.append((labels[f], f"{a.get(f)} -> {b.get(f)}"))
    return out
