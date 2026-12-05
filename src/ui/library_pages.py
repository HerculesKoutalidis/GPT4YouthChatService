"""
library_pages.py: the Admin "Library" tab. Editors and admins add PDFs, edit
their details, re-index or remove them; admins also manage index snapshots.

Every change becomes a job for the single background worker (library_store),
so the page stays responsive and the shared GPU indexes one document at a time.
"""

from __future__ import annotations

import os

import streamlit as st

import library_store as lib
import timefmt
from src.ingestion.catalog import SUPPORTED_LANGS

LANG_NAMES = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "it": "Italian",
              "pt": "Portuguese", "nl": "Dutch"}
STATUS = {
    "indexed": ("In search", "🟢"),
    "queued": ("Waiting", "🕓"),
    "indexing": ("Indexing", "⚙️"),
    "failed": ("Failed", "🔴"),
    "removed": ("Removed", "⚪"),
    "not_indexed": ("Not in search", "🟠"),
}
JOB_NAMES = {"index": "Index", "remove": "Remove", "restore_doc": "Put back", "snapshot": "Snapshot",
             "restore_snapshot": "Restore snapshot", "sync": "Check index"}


def _fmt(ts) -> str:
    return timefmt.fmt(ts)


def _status(s: str) -> str:
    label, icon = STATUS.get(s, (s, ""))
    return f"{icon} {label}"


def _flash(kind: str, msg: str) -> None:
    st.session_state["lib_flash"] = (kind, msg)


def _show_flash() -> None:
    box = st.container()  # always there, so the page below keeps its place
    f = st.session_state.pop("lib_flash", None)
    if f:
        getattr(box, f[0])(f[1])


# --- Jobs -----------------------------------------------------------------------
@st.fragment(run_every=3)
def _jobs_panel() -> None:
    active = lib.jobs(active_only=True, limit=50)
    was = st.session_state.get("lib_active", 0)
    st.session_state["lib_active"] = len(active)
    if was and not active:  # something finished: refresh the whole tab
        st.rerun(scope="app")
    if not lib.worker_alive():
        st.warning("The indexing worker is not running. Reload the page to start it.")
    for j in reversed(active):
        what = j["file_name"] or (j["arg"] and f"#{j['arg']}") or ""
        if j["status"] == "running":
            st.info(f"**{JOB_NAMES.get(j['kind'], j['kind'])}** {what}: {j['message'] or 'working'}…",
                    icon=":material/progress_activity:")
        else:
            st.caption(f"Waiting: {JOB_NAMES.get(j['kind'], j['kind'])} {what}")


def _recent_jobs() -> None:
    rows = lib.jobs(limit=15)
    if not rows:
        return
    with st.expander("Recent library activity"):
        st.dataframe([{
            "When": _fmt(j["finished_at"] or j["created_at"]),
            "Job": JOB_NAMES.get(j["kind"], j["kind"]),
            "Document": j["file_name"] or "",
            "By": j["requested_by"] or "",
            "Result": {"done": "✅", "failed": "❌", "running": "⚙️", "queued": "🕓"}.get(j["status"], "")
                      + " " + (j["message"] or ""),
        } for j in rows], width="stretch", hide_index=True)


# --- Documents ------------------------------------------------------------------
def _meta_fields(prefix: str, doc: dict | None = None, default_title: str = "") -> dict:
    d = doc or {}
    langs = sorted(SUPPORTED_LANGS, key=lambda c: (c != "en", LANG_NAMES.get(c, c)))
    lang = (d.get("language") or "en").lower()
    c1, c2 = st.columns([3, 1])
    title = c1.text_input("Title *", d.get("title") or default_title, key=f"{prefix}_title")
    year = c2.text_input("Year", d.get("year") or "", key=f"{prefix}_year")
    c1, c2, c3 = st.columns(3)
    language = c1.selectbox("Language *", langs, index=langs.index(lang) if lang in langs else 0,
                            format_func=lambda c: LANG_NAMES.get(c, c), key=f"{prefix}_lang")
    types = lib.DOC_TYPES
    dt = d.get("doc_type") or "guide"
    doc_type = c2.selectbox("Type", types, index=types.index(dt) if dt in types else len(types) - 1,
                            format_func=str.capitalize, key=f"{prefix}_type")
    country = c3.text_input("Country", d.get("country") or "", key=f"{prefix}_country")
    tags = st.text_input("Topics", d.get("tags") or "", key=f"{prefix}_tags",
                         help="Comma-separated, for example: icebreakers, team building")
    summary = st.text_area("Short summary", d.get("summary") or "", key=f"{prefix}_summary",
                           height=90, help="Two or three sentences in English. Shown with sources.")
    c1, c2 = st.columns(2)
    who = c1.text_input("Who it helps", d.get("who_it_helps") or "", key=f"{prefix}_who")
    how = c2.text_input("How it helps", d.get("how_it_helps") or "", key=f"{prefix}_how")
    link = st.text_input("Source link", d.get("source_link") or "", key=f"{prefix}_link",
                         help="Where the original can be found online, if anywhere.")
    return {"title": title, "year": year, "language": language, "doc_type": doc_type,
            "country": country, "tags": tags, "summary": summary, "who_it_helps": who,
            "how_it_helps": how, "source_link": link}


def _documents(me: str) -> None:
    docs = lib.list_docs()
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Search the library", placeholder="Title, file or topic",
                      label_visibility="collapsed", key="lib_q")
    show = c2.selectbox("Show", ["All", "In search", "Needs attention", "Removed"],
                        label_visibility="collapsed", key="lib_show")
    want = {"In search": {"indexed"}, "Needs attention": {"failed", "not_indexed"},
            "Removed": {"removed"}}.get(show)
    ql = (q or "").lower().strip()
    rows = [d for d in docs
            if (not want or d["status"] in want)
            and (not ql or ql in f"{d['title']} {d['file_name']} {d['tags']}".lower())]
    if show == "All":
        rows = [d for d in rows if d["status"] != "removed"]
    if not rows:
        st.caption("No documents match." if docs else "The library is empty.")
        return
    table_key = f"lib_table_{show}_{ql}"
    files = [d["file_name"] for d in rows]

    def _picked() -> None:
        # Runs only when the user clicks a row. The table forgets its selection
        # whenever a status in it changes, so the open document is kept here.
        sel = st.session_state[table_key].selection.rows
        st.session_state["lib_open"] = files[sel[0]] if sel and sel[0] < len(files) else None

    st.dataframe(
        [{"Status": _status(d["status"]), "Title": d["title"] or d["file_name"],
          "Language": (d["language"] or "").upper(), "Type": (d["doc_type"] or "").capitalize(),
          "Passages": d["chunks"] or 0, "Indexed": _fmt(d["indexed_at"]),
          "Added by": d["added_by"] or ""} for d in rows],
        width="stretch", hide_index=True, on_select=_picked, selection_mode="single-row",
        key=table_key,
        column_config={"Passages": st.column_config.NumberColumn(format="%d")})
    st.caption(f"{len(rows)} documents. Select a row to see and edit its details.")
    doc = next((d for d in rows if d["file_name"] == st.session_state.get("lib_open")), None)
    if doc:
        _doc_details(me, doc)


def _doc_details(me: str, d: dict) -> None:
    fn = d["file_name"]
    busy = d["status"] in ("queued", "indexing")
    with st.container(border=True, key="lib_detail"):
        st.markdown(f"#### {d['title'] or fn}")
        bits = [_status(d["status"]), fn]
        if d["pages"]:
            bits.append(f"{d['pages']} pages")
        if d["chunks"]:
            bits.append(f"{d['chunks']} passages")
        if d["size_bytes"]:
            bits.append(f"{d['size_bytes'] / 1e6:.1f} MB")
        st.caption(" · ".join(bits))
        if d["message"]:
            (st.error if d["status"] == "failed" else st.caption)(d["message"])
        if d["status"] == "removed":
            st.caption("This document is not searched. Its PDF is kept, so it can be put back.")
            if st.button("Put back in search", icon=":material/undo:", disabled=busy, key=f"lib_back_{fn}"):
                lib.request("restore_doc", fn, me)
                _flash("success", f"{fn} will be indexed again.")
                st.rerun()
            return
        path = os.path.join(lib.PDF_DIR, fn)
        with st.form(f"lib_edit_{fn}", border=False):
            meta = _meta_fields(f"edit_{fn}", d)
            st.caption("Saving re-indexes the document, because its details are stored with every "
                       "passage. Answers keep using the current version until that finishes.")
            saved = st.form_submit_button("Save and re-index", type="primary", disabled=busy,
                                          icon=":material/save:")
        if saved:
            if not meta["title"].strip():
                st.error("A title is needed.")
            elif not os.path.isfile(path):
                st.error("The PDF is not in the library folder, so it cannot be re-indexed. "
                         "Upload it again under Add a document.")
            else:
                lib.update_meta(fn, meta, me)
                _flash("success", f"Saved. {fn} is queued for indexing.")
                st.rerun()
        c1, c2, c3 = st.columns(3)
        if c1.button("Re-index", icon=":material/refresh:", disabled=busy or not os.path.isfile(path),
                     key=f"lib_reindex_{fn}", width="stretch"):
            lib.request("index", fn, me)
            _flash("success", f"{fn} is queued for indexing.")
            st.rerun()
        if os.path.isfile(path):
            # The PDF is read only after a first click, not on every click on the page.
            ready = f"lib_dl_ready_{fn}"
            if not st.session_state.get(ready):
                c2.button("Download PDF", icon=":material/download:", key=f"lib_dlp_{fn}", width="stretch",
                          on_click=lambda: st.session_state.__setitem__(ready, True))
            else:
                with open(path, "rb") as f:
                    c2.download_button("Save the PDF", f.read(), file_name=fn, mime="application/pdf",
                                       icon=":material/save:", key=f"lib_dl_{fn}", type="primary",
                                       width="stretch", on_click=lambda: st.session_state.pop(ready, None))
        with c3.popover("Remove", icon=":material/delete:", width="stretch", disabled=busy):
            st.write("The assistant stops using this document. The PDF is kept and can be put back.")
            if st.button("Remove from search", type="primary", key=f"lib_rm_{fn}"):
                lib.request("remove", fn, me)
                _flash("success", f"{fn} will be removed from search.")
                st.rerun()


def _add(me: str) -> None:
    st.caption(f"PDF files with selectable text, up to {lib.MAX_UPLOAD_MB} MB. The document is "
               "searchable a minute or two after you add it (longer for big manuals).")
    up = st.file_uploader("PDF file", type=["pdf"], key=f"lib_up_{st.session_state.get('lib_up_n', 0)}")
    if not up:
        return
    data = up.getvalue()
    fn = lib.safe_file_name(up.name)
    info = {}
    try:
        import fitz
        with fitz.open(stream=data, filetype="pdf") as doc:
            info = {"pages": doc.page_count,
                    "chars": sum(len(p.get_text()) for p in doc),
                    "title": ((doc.metadata or {}).get("title") or "").strip()}
    except Exception as e:
        st.error(f"This PDF cannot be read ({e.__class__.__name__}).")
        return
    st.caption(f"{fn} · {info['pages']} pages · {len(data) / 1e6:.1f} MB")
    if info["chars"] < 200:
        st.warning("This PDF has almost no selectable text (it may be a scan), so the assistant "
                   "could not use it. Run it through OCR first.")
        return
    existing = lib.get_doc(fn)
    import hashlib
    same = lib.find_by_hash(hashlib.sha256(data).hexdigest())
    replace = True
    if same and same["file_name"] != fn:
        st.warning(f"The same file is already in the library as **{same['title'] or same['file_name']}**.")
    if existing and existing["status"] != "removed":
        replace = st.checkbox(f"Replace the existing **{existing['title'] or fn}** with this file",
                              key="lib_replace")
    default_title = info["title"] if len(info["title"]) > 3 else os.path.splitext(fn)[0].replace("_", " ")
    with st.form("lib_add", border=False):
        meta = _meta_fields(f"add_{fn}", existing if existing and existing["status"] != "removed" else None,
                            default_title)
        go = st.form_submit_button("Add to the library", type="primary", icon=":material/upload_file:")
    if go:
        if not meta["title"].strip():
            st.error("A title is needed.")
            return
        if not replace:
            st.error("Tick the box to replace the existing document, or rename the file.")
            return
        try:
            size, sha = lib.save_upload(lib.PDF_DIR, fn, data)
        except (ValueError, OSError) as e:
            st.error(str(e))
            return
        lib.add_doc(fn, meta, me, size, sha, info["pages"])
        st.session_state["lib_up_n"] = st.session_state.get("lib_up_n", 0) + 1
        _flash("success", f"{meta['title']} is added and queued for indexing.")
        st.rerun()


def _snapshots(me: str) -> None:
    st.caption("A snapshot is a copy of the whole search index. Take one before big changes; "
               f"restoring puts every document back as it was then. The newest {lib.KEEP_SNAPSHOTS} "
               "are kept.")
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    note = c1.text_input("Note (optional)", placeholder="For example: before adding the 2027 guides",
                         key="lib_snap_note")
    if c2.button("Take a snapshot", icon=":material/photo_camera:", width="stretch"):
        lib.request("snapshot", None, me, arg=note.strip())
        _flash("success", "Snapshot queued.")
        st.rerun()
    snaps = lib.snapshots()
    if not snaps:
        st.caption("No snapshots yet.")
    for s in snaps:
        with st.container(border=True):
            a, b, c = st.columns([3.6, 1.4, 1.2], vertical_alignment="center")
            a.markdown(f"**{_fmt(s['created_at'])}** by {s['created_by'] or 'system'}  \n"
                       f"{s['doc_count']} documents · {s['chunk_count']} passages · "
                       f"{(s['size_bytes'] or 0) / 1e6:.0f} MB"
                       + (f"  \n_{s['note']}_" if s["note"] else ""))
            with b.popover("Restore", icon=":material/settings_backup_restore:", width="stretch"):
                st.write("Every document goes back to how it was at this snapshot. Changes made "
                         "since then are lost from search (the PDFs stay in the folder).")
                typed = st.text_input("Type RESTORE to confirm", key=f"lib_rs_{s['id']}")
                if st.button("Restore the index", type="primary", disabled=typed.strip() != "RESTORE",
                             key=f"lib_rsb_{s['id']}"):
                    lib.request("restore_snapshot", None, me, arg=str(s["id"]))
                    _flash("success", "Restore queued. Answers may miss documents for a minute.")
                    st.rerun()
            if c.button("Delete", icon=":material/delete:", key=f"lib_sd_{s['id']}",
                        width="stretch"):
                lib.delete_snapshot(s["id"], me)
                st.rerun()
    free = lib.disk_free_gb(lib.PDF_DIR if os.path.isdir(lib.PDF_DIR) else "/")
    if free >= 0:
        st.caption(f"Free disk space on the server: {free:.0f} GB.")


def library_tab(me: str, role: str) -> None:
    lib.start_worker()
    if not st.session_state.get("lib_checked"):
        st.session_state["lib_checked"] = True
        if not lib.list_docs() and not lib.jobs(active_only=True):
            lib.request("sync", None, me)

    s = lib.summary()
    attention = sum(s.get(k, {}).get("docs", 0) for k in ("failed", "not_indexed"))
    working = sum(s.get(k, {}).get("docs", 0) for k in ("queued", "indexing"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents in search", s.get("indexed", {}).get("docs", 0))
    m2.metric("Passages", f"{s.get('indexed', {}).get('chunks', 0):,}")
    m3.metric("Being indexed", working)
    m4.metric("Need attention", attention)

    _jobs_panel()
    _show_flash()
    views = ["Documents", "Add a document"] + (["Snapshots"] if role == "admin" else [])
    view = st.segmented_control("Library", views, default="Documents", key="lib_view",
                                label_visibility="collapsed") or "Documents"
    if view == "Documents":
        _documents(me)
        if st.button("Check against the index", icon=":material/sync:", key="lib_sync",
                     help="Picks up documents indexed from the command line and refreshes counts."):
            lib.request("sync", None, me)
            st.rerun()
    elif view == "Add a document":
        _add(me)
    else:
        _snapshots(me)
    _recent_jobs()
