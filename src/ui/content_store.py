"""
content_store.py: what users read (site texts, notice banner) and what they
tell us back (ratings on answers).

Site texts live in the settings table under 'site_texts' (every save is in the
activity log). Anything not saved there falls back to DEFAULT_TEXTS, which match
the texts the app shipped with.

Ratings: one row per rated answer, keyed by (conversation, message seq). The
question and answer are copied in, so the team can read them even if the user
later deletes the conversation; users are told ratings are shared with the team.
"""

from __future__ import annotations

import time

import access_store as access
from chat_store import _connect

TEXTS_KEY = "site_texts"

DEFAULT_TEXTS = {
    "page_title": "GPT4Youth Assistant",
    "pill": "Youth work · Erasmus+ · Non-formal learning",
    # *word* is shown in the project green.
    "greeting": "how can I *help* today?",
    "lead": ("Ask for activities, methods and programme guidance. Answers draw on youth-work "
             "manuals and EU programme guides, with the sources listed under each answer."),
    "starters": [
        {"label": "Plan an icebreaker",
         "question": "Suggest an icebreaker activity for a youth exchange with 20 participants from 4 countries."},
        {"label": "Design a workshop",
         "question": "Design a 90-minute workshop on online hate speech for 15 to 17 year olds."},
        {"label": "Erasmus+ funding",
         "question": "Which Erasmus+ actions can a small youth organisation apply for, and what are the deadlines?"},
        {"label": "Youthpass",
         "question": "What is Youthpass and how do I use it to help participants reflect on their learning?"},
    ],
    "input_placeholder": "Ask about youth work, activities or Erasmus+...",
    "footnote": ("GPT4Youth can make mistakes. Check important details against the sources listed "
                 "with each answer."),
    "notice": {"active": False, "level": "info", "text": ""},
}
NOTICE_LEVELS = {"info": "Information (blue)", "warning": "Warning (yellow)", "success": "Good news (green)"}
MAX_STARTERS = 4


def site_texts() -> dict:
    try:
        saved = access.get_setting(TEXTS_KEY, {}) or {}
    except Exception:  # first start: the settings table is created a moment later
        saved = {}
    out = {k: saved.get(k, v) for k, v in DEFAULT_TEXTS.items()}
    out["notice"] = {**DEFAULT_TEXTS["notice"], **(saved.get("notice") or {})}
    out["starters"] = [s for s in (out["starters"] or [])
                       if (s.get("label") or "").strip() and (s.get("question") or "").strip()][:MAX_STARTERS]
    return out


def save_site_texts(texts: dict, actor: str) -> None:
    clean = {k: texts.get(k, DEFAULT_TEXTS[k]) for k in DEFAULT_TEXTS}
    access.set_setting(TEXTS_KEY, clean, actor)


def reset_site_texts(actor: str) -> None:
    access.set_setting(TEXTS_KEY, {}, actor)


# --- ratings on answers ----------------------------------------------------------

def init_content() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id  TEXT NOT NULL,
                seq              INTEGER NOT NULL,
                user_id          TEXT NOT NULL,
                rating           INTEGER NOT NULL,      -- 1 helpful, 0 not helpful
                comment          TEXT NOT NULL DEFAULT '',
                question         TEXT NOT NULL DEFAULT '',
                answer           TEXT NOT NULL DEFAULT '',
                provider         TEXT,
                model            TEXT,
                created_at       REAL NOT NULL,
                updated_at       REAL NOT NULL,
                UNIQUE(conversation_id, seq)
            );
            CREATE INDEX IF NOT EXISTS idx_feedback_time ON feedback(updated_at DESC);
            """
        )


def _owned(conn, conv_id: str, user_id: str) -> bool:
    return conn.execute("SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                        (conv_id, user_id)).fetchone() is not None


def ratings_for(conv_id: str, user_id: str) -> dict[int, dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT seq, rating, comment FROM feedback WHERE conversation_id = ? AND user_id = ?",
            (conv_id, user_id)).fetchall()
    return {r["seq"]: {"rating": r["rating"], "comment": r["comment"]} for r in rows}


def rate(conv_id: str, seq: int, user_id: str, rating: int | None, comment: str | None = None) -> None:
    """Save (or with rating None, remove) a rating on the answer at seq."""
    now = time.time()
    with _connect() as conn:
        if not _owned(conn, conv_id, user_id):
            return
        if rating is None:
            conn.execute("DELETE FROM feedback WHERE conversation_id = ? AND seq = ?", (conv_id, seq))
            return
        ans = conn.execute("SELECT role, content, created_at FROM messages WHERE conversation_id = ? "
                           "AND seq = ?", (conv_id, seq)).fetchone()
        if not ans or ans["role"] != "assistant":
            return
        q = conn.execute("SELECT content FROM messages WHERE conversation_id = ? AND seq = ? "
                         "AND role = 'user'", (conv_id, seq - 1)).fetchone()
        # The model that wrote it: the last answer logged for this conversation
        # before the answer was stored.
        m = conn.execute("SELECT provider, model FROM usage_log WHERE conversation_id = ? AND ts <= ? "
                         "ORDER BY ts DESC LIMIT 1", (conv_id, ans["created_at"] + 1)).fetchone()
        conn.execute(
            "INSERT INTO feedback (conversation_id, seq, user_id, rating, comment, question, answer, "
            "provider, model, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(conversation_id, seq) DO UPDATE SET rating = excluded.rating, "
            "comment = COALESCE(?, feedback.comment), updated_at = excluded.updated_at",
            (conv_id, seq, user_id, int(rating), (comment or "").strip(), q["content"] if q else "",
             ans["content"], m["provider"] if m else None, m["model"] if m else None, now, now,
             comment.strip() if comment is not None else None))


def clear_from(conv_id: str, seq: int, user_id: str) -> None:
    """Drop ratings on answers that are being replaced (prompt edited)."""
    with _connect() as conn:
        if _owned(conn, conv_id, user_id):
            conn.execute("DELETE FROM feedback WHERE conversation_id = ? AND seq >= ?", (conv_id, seq))


def list_feedback(days: int | None = 30, rating: int | None = None) -> list[dict]:
    sql, args = "SELECT * FROM feedback WHERE 1 = 1", []
    if days:
        sql += " AND updated_at >= ?"
        args.append(time.time() - days * 86400)
    if rating is not None:
        sql += " AND rating = ?"
        args.append(rating)
    with _connect() as conn:
        return [dict(r) for r in conn.execute(sql + " ORDER BY updated_at DESC", args)]
