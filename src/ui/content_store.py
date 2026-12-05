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

# Help and privacy pages (Markdown). {contact} is replaced by the contact line
# below; {model_note} on the privacy page by a sentence about the model in use,
# so the page stays true when an admin switches to an external provider.
DEFAULT_HELP = """\
### What the assistant does
GPT4Youth helps youth workers, trainers and educators plan non-formal learning: activities, \
workshops, energisers, debriefs, and questions about Erasmus+ and the European Solidarity Corps. \
It answers from a library of youth-work manuals and the current EU programme guides, and lists \
the sources it used under each answer.

### Asking good questions
- Say who the activity is for: age, group size, countries or languages, and how long you have.
- Name the goal, for example "an energiser for a mixed group that does not share a language".
- For programme rules, name the action: "Youth Exchanges", "Small-scale Partnerships", \
"Solidarity Projects".
- Follow up in the same chat ("shorter", "for 12 year olds", "another one"): the assistant \
remembers the conversation.
- Write in your own language. The assistant answers in the language you write in.

### Reading the answers
- Each answer lists its sources with page numbers. Check figures, deadlines and eligibility \
rules there before you rely on them: the assistant can make mistakes.
- If the guides do not say something, the assistant should tell you so rather than guess.
- Answers take a few seconds, because the assistant checks its reasoning before it replies.

### Your conversations
- **New chat** starts a fresh conversation. Past ones are listed in the sidebar.
- Use the ⋮ menu next to a conversation to rename or delete it.
- **Edit** under your last question lets you change it and get a new answer.
- 👍 / 👎 under an answer tells the team what works. You can add a comment. Ratings are \
shared with the GPT4Youth team.

### Light or dark
The app follows your device. To change it, open the menu at the top right, then \
Settings, then Choose app theme.

### Questions or problems
Write to {contact}
"""

DEFAULT_PRIVACY = """\
This notice explains what the GPT4Youth Assistant stores about you, why, and for how long. \
The assistant is part of the Erasmus+ project GPT4YOUTH (2024-1-ES02-KA220-YOU-000254878), \
co-funded by the European Union. EPU-NTUA, National Technical University of Athens, hosts it \
on NTUA servers in Greece and is the controller of your data. EPU-NTUA has committed to keep \
the service running for at least five years.

**Data protection officer:** {contact}

### What we store
- **Your account:** the e-mail address you sign in with, when you signed up and last visited, \
and whether your access is approved.
- **Your conversations:** your questions, the answers, and the chat titles, so you can \
return to them.
- **Ratings:** if you rate an answer, the rating, your comment, and a copy of that question \
and answer.
- **Usage records:** for each answer, the time, the model used, its length in tokens and how \
long it took. These records do not contain your text.

### Why
To give you access to the assistant, keep your conversations, run and secure the service, \
and improve the assistant's answers within the project. We do not use your data for \
advertising, do not sell it, and do not build profiles of you.

### Legal basis
- **Your account and conversations:** needed to provide the service you sign up for \
(GDPR Article 6(1)(b)).
- **Ratings and comments:** given only if you choose to rate an answer, so on the basis of your \
consent (Article 6(1)(a)). You can remove a rating at any time.
- **Usage records and security logs:** our legitimate interest in running a secure, reliable \
service and evaluating it within the project (Article 6(1)(f)).

### Who can see it
- Project administrators see account details, the number of questions per user, usage \
records, and ratings with their comments. The app does not show them your conversations.
- The technical team can reach the database on the server when needed to keep the service \
running.
- {model_note}
- Sign-in runs through the NTUA Keycloak service. If you choose "Sign in with Google", \
Google's own privacy terms apply to that step.

### How long we keep it
- Conversations stay until you delete them, or until you ask us to delete your account.
- Ratings and usage records are kept while the service runs, to evaluate and improve the \
assistant, and deleted when it closes.
- Deleting a conversation removes it from the live database at once. Copies in server \
backups are overwritten as backups rotate.

### Cookies
Only the cookies needed to keep you signed in. No analytics or advertising cookies.

### Your rights
You can ask for a copy of your data, for corrections, or for your account and data to be \
deleted. You can also object to how we use it. Write to the data protection officer named \
above. You can also complain to the Hellenic Data Protection Authority (www.dpa.gr).

_The European Union's funding does not mean it endorses this service or is responsible for \
how the data is handled._
"""
DEFAULT_CONTACT = "Dr Christos Ntanos, EPU-NTUA, cntanos@epu.ntua.gr."
DEFAULT_TEXTS.update({"help_page": DEFAULT_HELP, "privacy_page": DEFAULT_PRIVACY,
                      "contact": DEFAULT_CONTACT})


def model_note(llm: dict) -> str:
    """One sentence on where answers are produced, from the model in use."""
    if (llm or {}).get("type", "local") == "local":
        return ("Answers are produced by a language model running on the project's own server at "
                "NTUA. Your questions are not sent to any outside AI company.")
    name = llm.get("conn_name") or llm.get("type")
    return (f"Answers are currently produced by an outside AI service ({name}). The current conversation and "
            f"the passages found in the library are sent to it to write the answer; it does not "
            f"receive your e-mail address.")


def page_markdown(kind: str, texts: dict, llm: dict | None = None) -> str:
    """The Help ('help') or privacy ('privacy') page, ready to show."""
    body = texts.get(f"{kind}_page") or DEFAULT_TEXTS[f"{kind}_page"]
    contact = (texts.get("contact") or DEFAULT_CONTACT).strip()
    return body.replace("{contact}", contact).replace("{model_note}", model_note(llm or {}))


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
    """Save the texts given; any text not given keeps its current value."""
    current = site_texts()
    clean = {k: texts.get(k, current.get(k, DEFAULT_TEXTS[k])) for k in DEFAULT_TEXTS}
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
