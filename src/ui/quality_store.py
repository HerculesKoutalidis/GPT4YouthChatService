"""
quality_store.py: a fixed set of test questions that admins run against the
live assistant, then mark each answer Good or Needs work.

Runs start only when an admin presses the button. A run asks the questions one
at a time in a background thread (the GPU is shared, and the page stays usable),
with the model and published instructions that were live when it started.
One run at a time per app; a run cut short by a restart is marked as stopped.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback

import access_store as access
import profile_store as ps
from chat_store import _connect

log = logging.getLogger("gpt4youth.quality")

MAX_QUESTIONS = 25          # per run, to keep runs short and cheap
MARKS = {"good": "Good", "needs_work": "Needs work"}
_lock = threading.Lock()


def init_quality() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS eval_questions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                question    TEXT NOT NULL,
                expectation TEXT NOT NULL DEFAULT '',
                active      INTEGER NOT NULL DEFAULT 1,
                created_at  REAL NOT NULL,
                created_by  TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_runs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at      REAL NOT NULL,
                finished_at     REAL,
                started_by      TEXT NOT NULL,
                profile_version INTEGER,
                provider        TEXT,
                model           TEXT,
                status          TEXT NOT NULL,    -- running, done, stopped
                total           INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS eval_results (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id        INTEGER NOT NULL,
                question_id   INTEGER NOT NULL,
                question      TEXT NOT NULL,
                answer        TEXT NOT NULL DEFAULT '',
                sources       TEXT NOT NULL DEFAULT '[]',
                latency_ms    INTEGER,
                input_tokens  INTEGER,
                output_tokens INTEGER,
                error         TEXT,
                mark          TEXT,
                note          TEXT NOT NULL DEFAULT '',
                marked_by     TEXT,
                UNIQUE(run_id, question_id)
            );
            """
        )
        # A restart kills the worker thread: close any run it left open.
        conn.execute("UPDATE eval_runs SET status = 'stopped', finished_at = ? WHERE status = 'running'",
                     (time.time(),))


# --- questions ----------------------------------------------------------------------

def list_questions(active_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM eval_questions" + (" WHERE active = 1" if active_only else "") + " ORDER BY id"
    with _connect() as conn:
        return [dict(r) for r in conn.execute(sql)]


def add_question(question: str, expectation: str, actor: str) -> str | None:
    question = (question or "").strip()
    if not question:
        return "Write the question first."
    with _connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM eval_questions WHERE active = 1").fetchone()[0]
        if n >= MAX_QUESTIONS:
            return f"The test set holds at most {MAX_QUESTIONS} active questions."
        conn.execute("INSERT INTO eval_questions (question, expectation, created_at, created_by) "
                     "VALUES (?, ?, ?, ?)", (question, (expectation or "").strip(), time.time(), actor))
    access.audit(actor, "quality:add_question", None, question[:200])
    return None


def update_question(qid: int, question: str, expectation: str, active: bool, actor: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE eval_questions SET question = ?, expectation = ?, active = ? WHERE id = ?",
                     ((question or "").strip(), (expectation or "").strip(), 1 if active else 0, qid))
    access.audit(actor, "quality:edit_question", None, f"#{qid}")


# --- runs ---------------------------------------------------------------------------

def running() -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE status = 'running' ORDER BY id DESC "
                           "LIMIT 1").fetchone()
    return dict(row) if row else None


def list_runs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT r.*, (SELECT COUNT(*) FROM eval_results e WHERE e.run_id = r.id) AS answered, "
            "(SELECT COUNT(*) FROM eval_results e WHERE e.run_id = r.id AND e.mark = 'good') AS good, "
            "(SELECT COUNT(*) FROM eval_results e WHERE e.run_id = r.id AND e.mark = 'needs_work') "
            "AS needs_work, (SELECT COUNT(*) FROM eval_results e WHERE e.run_id = r.id AND "
            "e.error IS NOT NULL) AS errors FROM eval_runs r ORDER BY r.id DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def results(run_id: int) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM eval_results WHERE run_id = ? ORDER BY question_id",
                            (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["sources"] = json.loads(d["sources"] or "[]")
        out.append(d)
    return out


def mark(result_id: int, mark_: str | None, note: str, actor: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE eval_results SET mark = ?, note = ?, marked_by = ? WHERE id = ?",
                     (mark_ if mark_ in MARKS else None, (note or "").strip(), actor, result_id))


def start_run(engine, llm: dict, profile: dict, actor: str) -> str | None:
    """Start a run in the background. Returns an error message, or None."""
    questions = list_questions(active_only=True)[:MAX_QUESTIONS]
    if not questions:
        return "Add at least one question first."
    with _lock:
        if running():
            return "A run is already in progress."
        with _connect() as conn:
            cur = conn.execute(
                "INSERT INTO eval_runs (started_at, started_by, profile_version, provider, model, status, "
                "total) VALUES (?, ?, ?, ?, ?, 'running', ?)",
                (time.time(), actor, ps.live_id(), llm.get("conn_name") or llm.get("type"),
                 llm.get("model", ""), len(questions)))
            run_id = cur.lastrowid
    access.audit(actor, "quality:run", None, f"run {run_id}, {len(questions)} questions, "
                 f"{llm.get('model', '')}")
    threading.Thread(target=_work, args=(run_id, questions, engine, llm, profile, actor),
                     name=f"quality-run-{run_id}", daemon=True).start()
    return None


def _work(run_id: int, questions: list[dict], engine, llm: dict, profile: dict, actor: str) -> None:
    for q in questions:
        row = {"answer": "", "sources": "[]", "error": None, "latency_ms": None,
               "input_tokens": None, "output_tokens": None}
        stream = None
        try:
            msgs = [{"role": "system", "content": profile["system_instructions"]},
                    {"role": "user", "content": q["question"]}]
            stream, sources = engine.get_llm_response_with_sources(msgs, q["question"], llm, profile)
            row["answer"] = "".join(stream)
            row["sources"] = json.dumps([{"n": s.get("n"), "title": s.get("title"),
                                          "pages": s.get("pages")} for s in sources])
        except Exception as e:  # keep going: one failed question should not end the run
            log.warning("quality run %s question %s failed: %s", run_id, q["id"], traceback.format_exc())
            row["error"] = f"{type(e).__name__}: {e}"[:500]
        if stream is not None:
            meta = getattr(stream, "meta", {}) or {}
            row.update(latency_ms=meta.get("latency_ms"), input_tokens=meta.get("input_tokens"),
                       output_tokens=meta.get("output_tokens"))
            # Counted in Usage like any answer, so paid runs show up in the token totals.
            access.log_usage(f"quality test ({actor})", None, meta, ok=row["error"] is None)
        with _connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_results (run_id, question_id, question, answer, sources, "
                "latency_ms, input_tokens, output_tokens, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, q["id"], q["question"], row["answer"], row["sources"], row["latency_ms"],
                 row["input_tokens"], row["output_tokens"], row["error"]))
            if conn.execute("SELECT status FROM eval_runs WHERE id = ?", (run_id,)).fetchone()[0] != "running":
                return  # stopped by an admin
    with _connect() as conn:
        conn.execute("UPDATE eval_runs SET status = 'done', finished_at = ? WHERE id = ? "
                     "AND status = 'running'", (time.time(), run_id))


def stop_run(run_id: int, actor: str) -> None:
    """Stop after the question being answered now."""
    with _connect() as conn:
        conn.execute("UPDATE eval_runs SET status = 'stopped', finished_at = ? WHERE id = ? "
                     "AND status = 'running'", (time.time(), run_id))
    access.audit(actor, "quality:stop", None, f"run {run_id}")


def previous_results(run_id: int) -> dict[int, dict]:
    """Results of the latest earlier run, by question id, to compare with."""
    with _connect() as conn:
        prev = conn.execute("SELECT id FROM eval_runs WHERE id < ? ORDER BY id DESC LIMIT 1",
                            (run_id,)).fetchone()
    if not prev:
        return {}
    return {r["question_id"]: {**r, "run_id": prev["id"]} for r in results(prev["id"])}
