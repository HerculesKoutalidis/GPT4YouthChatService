"""
console_pages.py: Admin tabs for what users see and how well the assistant does.

- Site texts: welcome screen, starter questions, notice banner (admins and editors)
- Feedback: users' ratings on answers, with a CSV download (admins)
- Quality: a test set of questions, runs started by hand, answers marked Good or
  Needs work and compared with the previous run (admins)
- csv_download(): the CSV button used by the Usage and Activity log tabs too
"""

from __future__ import annotations

import csv
import io

import streamlit as st

import access_store as access
import content_store as content
import quality_store as quality
import timefmt


def csv_download(label: str, rows, filename: str, key: str, on_demand: bool = False) -> None:
    """A download button for rows as CSV (UTF-8 with BOM, so Excel shows Greek correctly).

    rows may be a function. With on_demand, the file is built only after a first click
    ("Prepare"), so a large export does not slow every click on the page."""
    ready = f"{key}_ready"
    if on_demand and not st.session_state.get(ready):
        st.button(label, icon=":material/download:", key=f"{key}_prep",
                  on_click=lambda: st.session_state.__setitem__(ready, True),
                  help="Prepares the file, then shows a button to save it.")
        return
    rows = rows() if callable(rows) else rows
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if on_demand:
        st.download_button(f"Save {filename}" if rows else "Nothing to download",
                           data=buf.getvalue().encode("utf-8-sig"), file_name=filename,
                           mime="text/csv", icon=":material/save:", key=key, disabled=not rows,
                           type="primary", on_click=lambda: st.session_state.pop(ready, None))
        return
    st.download_button(label, data=buf.getvalue().encode("utf-8-sig"), file_name=filename,
                       mime="text/csv", icon=":material/download:", key=key, disabled=not rows,
                       on_click="ignore")


def _flash(area: str) -> None:
    # Always one container, so what is below keeps its place (and stays open)
    # when a message comes and goes. One message slot per tab.
    box = st.container()
    msg = st.session_state.pop(f"console_flash_{area}", None)
    if msg:
        box.success(msg)


# --- Site texts ---------------------------------------------------------------------

def site_texts_tab(me: str) -> None:
    _flash("texts")
    t = content.site_texts()
    info = access.setting_info(content.TEXTS_KEY)
    if info:
        st.caption(f"Last saved {timefmt.fmt(info['updated_at'])} by {info['updated_by']}. "
                   "Changes show to users on their next click or page load.")
    else:
        st.caption("Users see the original texts. Changes show on their next click or page load.")

    with st.form("site_texts"):
        st.subheader("Notice banner")
        st.caption("A message shown above the chat for everyone, for example planned downtime.")
        n = t["notice"]
        n_active = st.toggle("Show the notice", value=bool(n.get("active")))
        levels = list(content.NOTICE_LEVELS)
        n_level = st.selectbox("Style", levels, index=levels.index(n.get("level", "info"))
                               if n.get("level") in levels else 0,
                               format_func=content.NOTICE_LEVELS.get)
        n_text = st.text_area("Notice text", value=n.get("text", ""), max_chars=500, height=80)

        st.subheader("Welcome screen")
        pill = st.text_input("Label above the greeting", value=t["pill"], max_chars=80)
        greeting = st.text_input("Greeting, after \"Hello <name>,\"", value=t["greeting"], max_chars=80,
                                 help="Put a word between stars, like *help*, to show it in green.")
        lead = st.text_area("Introduction", value=t["lead"], max_chars=400, height=90)

        st.subheader("Starter questions")
        st.caption(f"Up to {content.MAX_STARTERS}. Leave both boxes empty to drop one.")
        starters = []
        for i in range(content.MAX_STARTERS):
            s = t["starters"][i] if i < len(t["starters"]) else {"label": "", "question": ""}
            c1, c2 = st.columns([1, 3])
            label = c1.text_input(f"Button {i + 1}", value=s["label"], max_chars=40, key=f"st_l_{i}")
            question = c2.text_input(f"Question {i + 1}", value=s["question"], max_chars=300,
                                     key=f"st_q_{i}")
            starters.append({"label": label.strip(), "question": question.strip()})

        st.subheader("Chat")
        placeholder = st.text_input("Text in the empty question box", value=t["input_placeholder"],
                                    max_chars=100)
        footnote = st.text_area("Note under the question box", value=t["footnote"], max_chars=300,
                                height=70)
        page_title = st.text_input("Browser tab title", value=t["page_title"], max_chars=60)

        if st.form_submit_button("Save", type="primary", icon=":material/save:"):
            half = [s for s in starters if bool(s["label"]) != bool(s["question"])]
            if half:
                st.error("Each starter needs both a button text and a question.")
            elif n_active and not n_text.strip():
                st.error("Write the notice text, or switch the notice off.")
            else:
                content.save_site_texts({
                    "page_title": page_title.strip() or content.DEFAULT_TEXTS["page_title"],
                    "pill": pill.strip(), "greeting": greeting.strip(), "lead": lead.strip(),
                    "starters": [s for s in starters if s["label"]],
                    "input_placeholder": placeholder.strip(), "footnote": footnote.strip(),
                    "notice": {"active": n_active, "level": n_level, "text": n_text.strip()},
                }, me)
                st.session_state["console_flash_texts"] = "Saved. Users see the new texts now."
                st.rerun()

    with st.popover("Go back to the original texts", icon=":material/restart_alt:"):
        st.write("This replaces every text on this page with the one the app shipped with, "
                 "and switches the notice off.")
        if st.button("Yes, go back", key="texts_reset", type="primary"):
            content.reset_site_texts(me)
            for k in [k for k in st.session_state if k.startswith(("st_l_", "st_q_"))]:
                del st.session_state[k]
            st.session_state["console_flash_texts"] = "The original texts are back."
            st.rerun()

    st.divider()
    with st.form("site_pages"):
        st.subheader("Help and privacy pages")
        st.caption("Users open these from the sidebar on every screen, also while their account waits "
                   "for approval. Write in Markdown: ### for a heading, - for a list, **bold**. "
                   "{contact} is replaced by the contact line below. On the privacy page, {model_note} "
                   "becomes a sentence on where answers are produced, which follows the model chosen "
                   "in Admin > Models.")
        contact = st.text_input("Contact line", value=t["contact"], max_chars=300,
                                help="For example: Write to gpt4youth@example.org.")
        help_page = st.text_area("Help page", value=t["help_page"], height=320, max_chars=8000)
        privacy_page = st.text_area("Privacy notice", value=t["privacy_page"], height=320,
                                    max_chars=12000)
        if st.form_submit_button("Save pages", type="primary", icon=":material/save:"):
            if not help_page.strip() or not privacy_page.strip():
                st.error("Neither page can be empty.")
            else:
                content.save_site_texts({"contact": contact.strip(), "help_page": help_page.strip() + "\n",
                                         "privacy_page": privacy_page.strip() + "\n"}, me)
                st.session_state["console_flash_texts"] = "Pages saved. Users see them on their next click."
                st.rerun()
    with st.popover("Show the pages as users see them", icon=":material/visibility:"):
        for kind, label in (("help", "Help"), ("privacy", "Privacy notice")):
            st.markdown(f"## {label}")
            st.markdown(content.page_markdown(kind, t))


# --- Feedback ------------------------------------------------------------------------

def feedback_tab() -> None:
    c1, c2 = st.columns(2)
    days = c1.segmented_control("Period", [7, 30, 90, 0], default=30, key="fb_days",
                                format_func=lambda d: f"{d} days" if d else "All")
    which = c2.segmented_control("Show", ["all", "up", "down"], default="all", key="fb_which",
                                 format_func={"all": "All", "up": "Helpful",
                                              "down": "Not helpful"}.get) or "all"
    rows_all = content.list_feedback(days if days is not None else 30)
    up = sum(1 for r in rows_all if r["rating"] == 1)
    m1, m2, m3 = st.columns(3)
    m1.metric("Ratings", len(rows_all))
    m2.metric("Helpful", f"{round(100 * up / len(rows_all))}%" if rows_all else "n/a")
    m3.metric("With a comment", sum(1 for r in rows_all if r["comment"]))
    rows = [r for r in rows_all if which == "all" or r["rating"] == (1 if which == "up" else 0)]
    if not rows:
        st.caption("No ratings in this period yet.")
        return
    def _short(t: str, n: int = 160) -> str:
        t = " ".join((t or "").split())
        return t if len(t) <= n else t[:n - 1] + "…"

    ev = st.dataframe([{"When": timefmt.fmt(r["updated_at"]),
                        "Rating": "Helpful" if r["rating"] else "Not helpful", "Comment": r["comment"],
                        "Question": _short(r["question"], 120), "Answer": _short(r["answer"]),
                        "Model": r["model"] or "", "User": r["user_id"]} for r in rows],
                      hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      key=f"fb_tbl_{days}_{which}",
                      column_config={"Answer": st.column_config.TextColumn(width="large"),
                                     "Question": st.column_config.TextColumn(width="medium")})
    st.caption("Select a row to read the whole question and answer.")
    if ev.selection.rows and ev.selection.rows[0] < len(rows):
        r = rows[ev.selection.rows[0]]
        with st.container(border=True, key="fb_detail"):
            st.caption(f"{timefmt.fmt(r['updated_at'])} · {r['user_id']} · "
                       f"{'Helpful' if r['rating'] else 'Not helpful'}" + (f" · {r['model']}" if r["model"] else ""))
            if r["comment"]:
                st.markdown(f"**Comment:** {r['comment']}")
            st.markdown(f"**Question:** {r['question']}")
            st.markdown(r["answer"])
    csv_download("Download ratings (CSV)", lambda: [{
        "When": timefmt.fmt(r["updated_at"]), "Rating": "Helpful" if r["rating"] else "Not helpful",
        "Comment": r["comment"], "Question": r["question"], "Model": r["model"] or "",
        "User": r["user_id"], "Answer": r["answer"]} for r in rows],
        "gpt4youth-ratings.csv", "fb_csv", on_demand=True)
    st.caption("Users are told that ratings, with the question and answer, are shared with the "
               "GPT4Youth team.")


# --- Quality ---------------------------------------------------------------------------

def _is_paid(llm: dict) -> bool:
    return llm.get("type") != "local"


def quality_tab(me: str, engine, current_llm) -> None:
    _flash("quality")
    st.caption("Keep a short list of typical questions. Run them after changing the model, the "
               "instructions or the library, then mark each answer. Runs start only when you press "
               "Run, and ask one question at a time.")
    questions = quality.list_questions()
    active = [q for q in questions if q["active"]]

    with st.expander(f"Test questions ({len(active)} in use)", expanded=not questions or st.session_state.get("q_open", False),
                     icon=":material/checklist:"):
        with st.form("q_add", clear_on_submit=True):
            q = st.text_area("New question", max_chars=1000, height=80)
            exp = st.text_area("What a good answer includes (optional)", max_chars=1000, height=70)
            if st.form_submit_button("Add question", icon=":material/add:"):
                err = quality.add_question(q, exp, me)
                if err:
                    st.error(err)
                else:
                    st.session_state["console_flash_quality"] = "Question added."
                    st.session_state["q_open"] = True
                    st.rerun()
        for qq in questions:
            with st.form(f"q_edit_{qq['id']}"):
                st.markdown(f"**#{qq['id']}**" + ("" if qq["active"] else " (not in use)"))
                text = st.text_area("Question", value=qq["question"], max_chars=1000, height=70,
                                    key=f"q_t_{qq['id']}")
                exp = st.text_area("Good answer includes", value=qq["expectation"], max_chars=1000,
                                   height=60, key=f"q_e_{qq['id']}")
                use = st.checkbox("Use in runs", value=bool(qq["active"]), key=f"q_a_{qq['id']}")
                if st.form_submit_button("Save"):
                    if use and not qq["active"] and len(active) >= quality.MAX_QUESTIONS:
                        st.error(f"At most {quality.MAX_QUESTIONS} questions can be in use.")
                    else:
                        quality.update_question(qq["id"], text, exp, use, me)
                        st.session_state["console_flash_quality"] = f"Question #{qq['id']} saved."
                        st.session_state["q_open"] = True
                        st.rerun()

    st.subheader("Run the test set")
    llm = current_llm(engine)
    run = quality.running()
    if run:
        _run_progress(run["id"], me)
    else:
        st.markdown(f"Runs use the live model, **{llm.get('model', '')}** "
                    f"({llm.get('conn_name') or llm.get('type')}), and the published instructions.")
        if _is_paid(llm):
            st.warning(f"This model is billed by its provider. A run sends {len(active)} "
                       f"question{'' if len(active) == 1 else 's'}, "
                       "each with the retrieved document passages.", icon=":material/payments:")
        if st.button(f"Run {len(active)} question{'' if len(active) == 1 else 's'}", type="primary", icon=":material/play_arrow:",
                     disabled=not active):
            from profile_store import live
            err = quality.start_run(engine, llm, live(engine.default_profile), me)
            if err:
                st.error(err)
            else:
                st.rerun()

    runs = quality.list_runs()
    if not runs:
        return
    st.subheader("Runs")
    st.dataframe([{
        "Run": r["id"], "Started": timefmt.fmt(r["started_at"]), "By": r["started_by"],
        "Model": r["model"], "Instructions": f"Version {r['profile_version']}",
        "Answered": f"{r['answered']} of {r['total']}", "Good": r["good"],
        "Needs work": r["needs_work"], "Errors": r["errors"],
        "Status": {"running": "Running", "done": "Finished", "stopped": "Stopped"}.get(r["status"],
                                                                                      r["status"]),
    } for r in runs], hide_index=True, width="stretch")

    run_id = st.selectbox("Mark the answers of", [r["id"] for r in runs], key="qr_pick",
                          format_func=lambda i: f"Run {i}")
    res = quality.results(run_id)
    prev = quality.previous_results(run_id)
    expectations = {q["id"]: q["expectation"] for q in questions}
    csv_download("Download this run (CSV)", lambda: [{
        "Question": r["question"], "Answer": r["answer"], "Mark": quality.MARKS.get(r["mark"], ""),
        "Note": r["note"], "Previous mark": quality.MARKS.get((prev.get(r["question_id"]) or {}).get("mark"), ""),
        "Seconds": round((r["latency_ms"] or 0) / 1000, 1), "Error": r["error"] or ""} for r in res],
        f"gpt4youth-quality-run-{run_id}.csv", f"qr_csv_{run_id}", on_demand=True)
    if not res:
        return
    # One table of the run; the answer you select opens below it with its mark. Saving a
    # mark moves on to the next unmarked answer.
    ids = [r["id"] for r in res]
    open_key = f"qr_open_{run_id}"
    if st.session_state.get(open_key) not in ids:
        st.session_state[open_key] = next((r["id"] for r in res if not r["mark"]), ids[0])
    table_key = f"qr_tbl_{run_id}"

    def _picked() -> None:
        sel = st.session_state[table_key].selection.rows
        if sel and sel[0] < len(ids):
            st.session_state[open_key] = ids[sel[0]]

    badge = {"good": "🟢", "needs_work": "🟠"}
    st.dataframe([{
        "": "▶" if r["id"] == st.session_state[open_key] else "",
        "Question": r["question"][:120],
        "Mark": badge.get(r["mark"], "⚪") + " " + quality.MARKS.get(r["mark"], "Not marked"),
        "Previous run": quality.MARKS.get((prev.get(r["question_id"]) or {}).get("mark"), ""),
        "Seconds": round((r["latency_ms"] or 0) / 1000, 1),
        "Error": "yes" if r["error"] else ""} for r in res],
        hide_index=True, width="stretch", on_select=_picked, selection_mode="single-row",
        key=table_key)
    marked = sum(1 for r in res if r["mark"])
    st.caption(f"{marked} of {len(res)} marked. Select a row to read and mark that answer.")
    r = next(x for x in res if x["id"] == st.session_state[open_key])
    p = prev.get(r["question_id"])
    with st.container(border=True, key="qr_detail"):
        st.markdown(f"**{r['question']}**")
        if expectations.get(r["question_id"]):
            st.caption(f"Good answer includes: {expectations[r['question_id']]}")
        if r["error"]:
            st.error(f"No answer: {r['error']}")
        else:
            st.markdown(r["answer"])
            if r["sources"]:
                st.caption("Sources: " + "; ".join(f"{s['title']}" + (f" ({s['pages']})" if s.get("pages") else "")
                                                   for s in r["sources"]))
        if p:
            with st.popover(f"Run {p['run_id']} answer"
                            + (f" ({quality.MARKS[p['mark']]})" if p.get("mark") else "")):
                st.markdown(p["answer"] or p.get("error") or "")
        with st.form(f"mark_{r['id']}"):
            c1, c2 = st.columns([1, 2])
            m = c1.radio("Mark", list(quality.MARKS), horizontal=True,
                         index=list(quality.MARKS).index(r["mark"]) if r["mark"] in quality.MARKS else None,
                         format_func=quality.MARKS.get, key=f"mk_{r['id']}")
            note = c2.text_input("Note", value=r["note"], max_chars=300, key=f"mn_{r['id']}")
            if st.form_submit_button("Save mark and go to the next", type="primary"):
                quality.mark(r["id"], m, note, me)
                i = ids.index(r["id"])
                after = [x for x in res[i + 1:] + res[:i] if not x["mark"]]
                st.session_state[open_key] = (after[0] if after else res[(i + 1) % len(res)])["id"]
                st.rerun()


@st.fragment(run_every=3)
def _run_progress(run_id: int, me: str) -> None:
    runs = {r["id"]: r for r in quality.list_runs()}
    r = runs.get(run_id)
    if not r or r["status"] != "running":
        st.rerun()  # finished: redraw the whole tab
        return
    st.progress(r["answered"] / max(r["total"], 1),
                text=f"Run {run_id}: {r['answered']} of {r['total']} questions answered")
    if st.button("Stop after this question", icon=":material/stop:", key="qr_stop"):
        quality.stop_run(run_id, me)
        st.rerun()
