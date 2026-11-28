"""
library_store.py: the document library behind the Admin "Library" tab.

The search index (Qdrant) stays the source of truth for what the assistant
can find; these tables record the details editors enter, the job queue and
the index snapshots.

Indexing runs in ONE background thread per app process, one job at a time,
so uploads never compete for the shared GPU. Jobs survive a restart: a job
that was running when the app stopped is queued again on start.

Tables (same SQLite file as the chats)
------
library_docs(file_name PK, document_id, title, language, country, doc_type, tags,
             summary, who_it_helps, how_it_helps, source_link, year,
             status indexed|queued|indexing|failed|removed|not_indexed,
             pages, parents, chunks, size_bytes, sha256,
             added_by, added_at, updated_at, indexed_at, message)
library_jobs(id, kind index|remove|restore_doc|snapshot|restore_snapshot|sync,
             file_name, arg, status queued|running|done|failed,
             requested_by, created_at, started_at, finished_at, message)
library_snapshots(id, created_at, created_by, docs_name, parents_name,
                  size_bytes, doc_count, chunk_count, note)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import threading
import time
import traceback
import uuid

from chat_store import _connect
import access_store as access
import timefmt

log = logging.getLogger("library")

META_FIELDS = ["title", "language", "country", "doc_type", "tags", "summary",
               "who_it_helps", "how_it_helps", "source_link", "year"]
DOC_TYPES = ["manual", "guide", "toolkit", "report", "course", "other"]
MAX_UPLOAD_MB = 50
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Same folder as the command-line ingestion (src/ingestion/indexer.py reads it too).
PDF_DIR = os.environ.get("GPT4YOUTH_PDF_DIR") or os.path.join(_ROOT, "data", "raw_pdfs")
KEEP_SNAPSHOTS = 3


def _now() -> float:
    return time.time()


def document_id(file_name: str) -> str:
    """Same id the ingestion gives a document (uuid5 of the file name)."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, file_name))


def init_library() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS library_docs (
                file_name TEXT PRIMARY KEY, document_id TEXT,
                title TEXT DEFAULT '', language TEXT DEFAULT '', country TEXT DEFAULT '',
                doc_type TEXT DEFAULT '', tags TEXT DEFAULT '', summary TEXT DEFAULT '',
                who_it_helps TEXT DEFAULT '', how_it_helps TEXT DEFAULT '',
                source_link TEXT DEFAULT '', year TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'not_indexed',
                pages INTEGER, parents INTEGER, chunks INTEGER, size_bytes INTEGER, sha256 TEXT,
                added_by TEXT, added_at REAL, updated_at REAL, indexed_at REAL, message TEXT
            );
            CREATE TABLE IF NOT EXISTS library_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                file_name TEXT, arg TEXT, status TEXT NOT NULL DEFAULT 'queued',
                requested_by TEXT, created_at REAL, started_at REAL, finished_at REAL,
                message TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_library_jobs_status ON library_jobs(status, id);
            CREATE TABLE IF NOT EXISTS library_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL, created_by TEXT,
                docs_name TEXT, parents_name TEXT, size_bytes INTEGER,
                doc_count INTEGER, chunk_count INTEGER, note TEXT
            );
            """
        )


# --- Documents ------------------------------------------------------------------
def list_docs() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM library_docs ORDER BY lower(title), file_name").fetchall()
    return [dict(r) for r in rows]


def get_doc(file_name: str) -> dict | None:
    with _connect() as conn:
        r = conn.execute("SELECT * FROM library_docs WHERE file_name = ?", (file_name,)).fetchone()
    return dict(r) if r else None


def find_by_hash(sha256: str) -> dict | None:
    with _connect() as conn:
        r = conn.execute("SELECT * FROM library_docs WHERE sha256 = ? AND status != 'removed'",
                         (sha256,)).fetchone()
    return dict(r) if r else None


def _set_doc(conn, file_name: str, **fields) -> None:
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE library_docs SET {cols} WHERE file_name = ?", (*fields.values(), file_name))


def _clean_meta(meta: dict) -> dict:
    out = {k: str(meta.get(k) or "").strip() for k in META_FIELDS}
    out["language"] = out["language"].lower()
    out["tags"] = ", ".join(t.strip() for t in re.split(r"[,;\n]", out["tags"]) if t.strip())
    return out


def safe_file_name(name: str) -> str:
    """A plain, safe PDF file name (no folders, no odd characters)."""
    base = os.path.basename(name or "").strip()
    stem, _ = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9 ._()\-]+", "_", stem).strip(" ._") or "document"
    return stem[:120] + ".pdf"


def save_upload(pdf_dir: str, file_name: str, data: bytes) -> tuple[int, str]:
    """Write the PDF atomically. Returns (size, sha256)."""
    if not data.startswith(b"%PDF"):
        raise ValueError("This file is not a PDF.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    os.makedirs(pdf_dir, exist_ok=True)
    dest = os.path.join(pdf_dir, file_name)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return len(data), hashlib.sha256(data).hexdigest()


def add_doc(file_name: str, meta: dict, actor: str, size: int, sha: str, pages: int | None) -> int:
    """Create or replace a library entry and queue it for indexing."""
    m = _clean_meta(meta)
    with _connect() as conn:
        conn.execute(
            f"""INSERT INTO library_docs (file_name, document_id, {', '.join(META_FIELDS)},
                    status, pages, size_bytes, sha256, added_by, added_at, updated_at, message)
                VALUES (?, ?, {', '.join('?' * len(META_FIELDS))}, 'queued', ?, ?, ?, ?, ?, ?, '')
                ON CONFLICT(file_name) DO UPDATE SET
                    {', '.join(f'{k} = excluded.{k}' for k in META_FIELDS)},
                    status = 'queued', pages = excluded.pages, size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256, updated_at = excluded.updated_at, message = ''""",
            (file_name, document_id(file_name), *[m[k] for k in META_FIELDS],
             pages, size, sha, actor, _now(), _now()))
        access._audit(conn, actor, "library_add", file_name, m["title"])
        return _enqueue(conn, "index", file_name, actor)


def update_meta(file_name: str, meta: dict, actor: str) -> int:
    """Save new details and re-index (the details are stored with every chunk)."""
    m = _clean_meta(meta)
    with _connect() as conn:
        _set_doc(conn, file_name, status="queued", message="", **m)
        access._audit(conn, actor, "library_edit", file_name, m["title"])
        return _enqueue(conn, "index", file_name, actor)


def request(kind: str, file_name: str | None, actor: str, arg: str | None = None) -> int:
    with _connect() as conn:
        if file_name and kind in ("index", "remove", "restore_doc"):
            _set_doc(conn, file_name, status="queued", message="")
        access._audit(conn, actor, f"library_{kind}", file_name or arg, "")
        return _enqueue(conn, kind, file_name, actor, arg)


def _enqueue(conn, kind, file_name, actor, arg=None) -> int:
    if file_name:  # a newer request replaces a queued one for the same file
        conn.execute("DELETE FROM library_jobs WHERE status = 'queued' AND file_name = ?", (file_name,))
    cur = conn.execute(
        "INSERT INTO library_jobs (kind, file_name, arg, status, requested_by, created_at) "
        "VALUES (?, ?, ?, 'queued', ?, ?)", (kind, file_name, arg, actor, _now()))
    return cur.lastrowid


def jobs(active_only: bool = False, limit: int = 15) -> list[dict]:
    q = "SELECT * FROM library_jobs"
    if active_only:
        q += " WHERE status IN ('queued', 'running')"
    q += " ORDER BY id DESC LIMIT ?"
    with _connect() as conn:
        return [dict(r) for r in conn.execute(q, (limit,)).fetchall()]


def snapshots() -> list[dict]:
    with _connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM library_snapshots ORDER BY id DESC").fetchall()]


# --- Worker ---------------------------------------------------------------------
def _claim() -> dict | None:
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        r = conn.execute("SELECT * FROM library_jobs WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
        if not r:
            return None
        conn.execute("UPDATE library_jobs SET status = 'running', started_at = ?, message = '' "
                     "WHERE id = ?", (_now(), r["id"]))
        return dict(r)


def _job_msg(job_id: int, msg: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE library_jobs SET message = ? WHERE id = ?", (msg, job_id))


def _finish(job: dict, ok: bool, msg: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE library_jobs SET status = ?, finished_at = ?, message = ? WHERE id = ?",
                     ("done" if ok else "failed", _now(), msg, job["id"]))
        if not ok and job.get("file_name"):
            _set_doc(conn, job["file_name"], status="failed", message=msg)


def _run(job: dict) -> str:
    from src.ingestion import indexer as ix

    kind, fn = job["kind"], job.get("file_name")
    if kind in ("index", "restore_doc"):
        doc = get_doc(fn)
        if doc is None:
            raise ValueError("This document is no longer in the library.")
        if kind == "restore_doc":
            src = os.path.join(ix.REMOVED_DIR, fn)
            if os.path.isfile(src):
                os.replace(src, os.path.join(ix.PDF_DIR, fn))
        with _connect() as conn:
            _set_doc(conn, fn, status="indexing", message="")
        res = ix.index_file(fn, doc, progress=lambda m: _job_msg(job["id"], m))
        with _connect() as conn:
            _set_doc(conn, fn, status="indexed", pages=res["pages"], parents=res["parents"],
                     chunks=res["chunks"], indexed_at=_now(), message="")
        return f"{res['chunks']} passages from {res['pages']} pages in {res['seconds']} s"
    if kind == "remove":
        ix.remove_from_index(fn)
        src = os.path.join(ix.PDF_DIR, fn)
        if os.path.isfile(src):
            os.makedirs(ix.REMOVED_DIR, exist_ok=True)
            os.replace(src, os.path.join(ix.REMOVED_DIR, fn))
        with _connect() as conn:
            _set_doc(conn, fn, status="removed", parents=0, chunks=0, message="")
        return "Removed from the search index; the PDF is kept in the removed folder"
    if kind == "snapshot":
        return _take_snapshot(job)
    if kind == "restore_snapshot":
        snap = next((s for s in snapshots() if str(s["id"]) == str(job.get("arg"))), None)
        if snap is None:
            raise ValueError("That snapshot no longer exists.")
        ix.restore_snapshot_pair(snap["docs_name"], snap["parents_name"])
        sync_from_index(job.get("requested_by") or "system")
        return f"Index restored to the snapshot of {timefmt.fmt(snap['created_at'])}"
    if kind == "sync":
        n = sync_from_index(job.get("requested_by") or "system")
        return f"{n} documents found in the search index"
    raise ValueError(f"Unknown job type {kind}")


def _take_snapshot(job: dict) -> str:
    from src.ingestion import indexer as ix

    totals = ix.index_totals()
    pair = ix.create_snapshot_pair()
    size = sum(v["size"] or 0 for v in pair.values())
    with _connect() as conn:
        n_docs = conn.execute("SELECT COUNT(*) FROM library_docs WHERE status = 'indexed'").fetchone()[0]
        conn.execute(
            "INSERT INTO library_snapshots (created_at, created_by, docs_name, parents_name, size_bytes, "
            "doc_count, chunk_count, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), job.get("requested_by"), pair[ix.CHILD]["name"], pair[ix.PARENT]["name"], size,
             n_docs, totals.get(ix.CHILD, 0), job.get("arg") or ""))
        old = conn.execute("SELECT * FROM library_snapshots ORDER BY id DESC LIMIT -1 OFFSET ?",
                           (KEEP_SNAPSHOTS,)).fetchall()
    for s in old:  # keep the disk tidy: only the newest few
        ix.delete_snapshot_pair(s["docs_name"], s["parents_name"])
        with _connect() as conn:
            conn.execute("DELETE FROM library_snapshots WHERE id = ?", (s["id"],))
    return f"Snapshot taken ({size / 1e6:.0f} MB)"


def delete_snapshot(snap_id: int, actor: str) -> None:
    from src.ingestion import indexer as ix

    snap = next((s for s in snapshots() if s["id"] == snap_id), None)
    if snap is None:
        return
    ix.delete_snapshot_pair(snap["docs_name"], snap["parents_name"])
    with _connect() as conn:
        conn.execute("DELETE FROM library_snapshots WHERE id = ?", (snap_id,))
        access._audit(conn, actor, "library_snapshot_delete", str(snap_id), snap["docs_name"])


def sync_from_index(actor: str) -> int:
    """Bring the library list in line with the search index: add documents
    that were indexed from the command line, refresh counts, and list PDFs in
    the folder that are not indexed. Details typed on the website win over
    what the index holds."""
    from src.ingestion import indexer as ix

    indexed = {d["file_name"]: d for d in ix.scan_index()}
    on_disk = set()
    if os.path.isdir(ix.PDF_DIR):
        on_disk = {f for f in os.listdir(ix.PDF_DIR) if f.lower().endswith(".pdf")}
    # A document that is searchable again (for example after a snapshot
    # restore) gets its PDF back from the removed folder.
    for fn in set(indexed) - on_disk:
        src = os.path.join(ix.REMOVED_DIR, fn)
        if os.path.isfile(src):
            os.replace(src, os.path.join(ix.PDF_DIR, fn))
            on_disk.add(fn)
    known = {d["file_name"]: d for d in list_docs()}
    now = _now()
    with _connect() as conn:
        for fn, d in indexed.items():
            tags = d.get("tags") or []
            tags = ", ".join(tags) if isinstance(tags, list) else str(tags)
            if fn not in known:
                meta = {k: d.get(k) or "" for k in META_FIELDS} | {"tags": tags}
                size = os.path.getsize(os.path.join(ix.PDF_DIR, fn)) if fn in on_disk else None
                conn.execute(
                    f"""INSERT INTO library_docs (file_name, document_id, {', '.join(META_FIELDS)},
                        status, parents, chunks, size_bytes, added_by, added_at, updated_at, indexed_at, message)
                        VALUES (?, ?, {', '.join('?' * len(META_FIELDS))}, 'indexed', ?, ?, ?, ?, ?, ?, NULL, ?)""",
                    (fn, d["document_id"], *[str(meta[k]) for k in META_FIELDS], d["parents"],
                     d["chunks"], size, "command line", now, now,
                     "" if fn in on_disk else "The PDF is not in the library folder"))
            elif known[fn]["status"] not in ("queued", "indexing"):
                _set_doc(conn, fn, status="indexed", parents=d["parents"], chunks=d["chunks"],
                         message="" if fn in on_disk else "The PDF is not in the library folder")
        for fn, k in known.items():
            if fn not in indexed and k["status"] == "indexed":
                _set_doc(conn, fn, status="not_indexed", parents=0, chunks=0,
                         message="Not found in the search index")
        for fn in sorted(on_disk - set(indexed) - set(known)):
            conn.execute(
                "INSERT INTO library_docs (file_name, document_id, title, status, size_bytes, added_by, "
                "added_at, updated_at, message) VALUES (?, ?, ?, 'not_indexed', ?, ?, ?, ?, ?)",
                (fn, ix.document_id(fn), os.path.splitext(fn)[0], os.path.getsize(os.path.join(ix.PDF_DIR, fn)),
                 "library folder", now, now, "In the folder but not indexed"))
        access._audit(conn, actor, "library_sync", None, f"{len(indexed)} indexed")
    return len(indexed)


def _loop() -> None:
    with _connect() as conn:  # a job that was running when the app stopped
        conn.execute("UPDATE library_jobs SET status = 'queued', message = 'Restarted' "
                     "WHERE status = 'running'")
    while True:
        try:
            job = _claim()
        except Exception:
            log.exception("library queue")
            job = None
        if not job:
            time.sleep(2)
            continue
        try:
            _finish(job, True, _run(job))
        except Exception as e:
            log.error("library job %s failed: %s", job["id"], traceback.format_exc())
            _finish(job, False, str(e)[:500] or e.__class__.__name__)


_started = threading.Lock()
_thread: threading.Thread | None = None


def start_worker() -> None:
    """Start the single background worker of this process (idempotent)."""
    global _thread
    with _started:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_loop, name="g4y-library", daemon=True)
            _thread.start()


def worker_alive() -> bool:
    return _thread is not None and _thread.is_alive()


def disk_free_gb(path: str) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return -1.0


def summary() -> dict:
    with _connect() as conn:
        rows = conn.execute("SELECT status, COUNT(*) n, COALESCE(SUM(chunks), 0) c "
                            "FROM library_docs GROUP BY status").fetchall()
    return {r["status"]: {"docs": r["n"], "chunks": r["c"]} for r in rows}
