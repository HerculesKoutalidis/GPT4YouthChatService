"""
admin_pages.py: the admin area (users, models, assistant, usage, activity log).

Rendered by chatbot_backend.py only for role 'admin' (every tab) or 'editor'
(the Assistant and Library tabs); every action re-checks that on the same script run.
"""

from __future__ import annotations

import time

import streamlit as st

import access_store as access
import console_pages as console
import timefmt
import connection_store as cs
import profile_store as ps
from library_pages import library_tab
from src.engine import llm_providers as lp



def _fmt(ts) -> str:
    return timefmt.fmt(ts)


def current_llm(engine) -> dict:
    """The model answering users now (admin default, else config.yaml)."""
    return cs.current_llm(engine.default_llm)


# --- Users -----------------------------------------------------------------------

def _users_tab(me: str) -> None:
    users = access.list_users()
    pending = [u for u in users if u["status"] == "pending"]
    env_admins = access.env_admins()

    st.subheader(f"Waiting for approval ({len(pending)})")
    if not pending:
        st.caption("Nobody is waiting.")
    for u in pending:
        c1, c2, c3, c4 = st.columns([4, 3, 1.2, 1.2])
        c1.markdown(f"**{u['user_id']}**")
        note = u.get('note') or ''
        c2.caption(f"Signed up {_fmt(u['created_at'])}" + (f". {note.capitalize()}." if note and note != 'signed up' else ""))
        if c3.button("Approve", key=f"ap_{u['user_id']}", type="primary", use_container_width=True):
            _apply(access.set_status(u["user_id"], "approved", me))
        if c4.button("Decline", key=f"de_{u['user_id']}", use_container_width=True):
            _apply(access.set_status(u["user_id"], "revoked", me))

    st.subheader("All users")
    rows = [{
        "User": u["user_id"],
        "Status": u["status"],
        "Role": u["role"] + (" (server config)" if u["user_id"].lower() in env_admins else ""),
        "Conversations": u["conversations"],
        "Questions": u["questions"],
        "First seen": _fmt(u["created_at"]),
        "Last seen": _fmt(u["last_seen"]),
        "Decided by": u["decided_by"] or "",
    } for u in users]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.subheader("Change a user")
    ids = [u["user_id"] for u in users]
    if not ids:
        return
    target = st.selectbox("User", ids, key="admin_target")
    row = next(u for u in users if u["user_id"] == target)
    st.caption(f"Status **{row['status']}**, role **{row['role']}**.")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Approve", disabled=row["status"] == "approved", use_container_width=True):
        _apply(access.set_status(target, "approved", me))
    if b2.button("Block", disabled=row["status"] == "revoked", use_container_width=True):
        _apply(access.set_status(target, "revoked", me))
    role = b3.selectbox("Role", access.ROLES, index=access.ROLES.index(row["role"]),
                        key=f"role_{target}", label_visibility="collapsed",
                        format_func=lambda r: {"user": "User", "editor": "Editor (assistant settings)",
                                               "admin": "Admin (everything)"}[r])
    if b4.button("Set role", disabled=role == row["role"], use_container_width=True):
        _apply(access.set_role(target, role, me))


def _apply(error: str | None) -> None:
    if error:
        st.error(error)
    else:
        st.rerun()


# --- Models and connections -----------------------------------------------------------

def _nonce(name: str) -> int:
    """Widget key suffix. Bumping it gives a fresh, empty widget, which is how
    typed keys and model ids are cleared after a save."""
    return st.session_state.get(f"nonce_{name}", 0)


def _reset(name: str) -> None:
    st.session_state[f"nonce_{name}"] = _nonce(name) + 1


def _flash(kind: str, msg: str, area: str = "models") -> None:
    st.session_state[f"admin_flash_{area}"] = (kind, msg)


def _show_flash(area: str = "models") -> None:
    # Always one container, so the page layout (and which cards are open)
    # does not shift when a message comes and goes.
    box = st.container()
    f = st.session_state.pop(f"admin_flash_{area}", None)
    if f:
        getattr(box, f[0])(f[1])


def _icon(c: dict) -> str:
    if not c["enabled"]:
        return "⏸"
    return {1: "✅", 0: "❌"}.get(c["last_test_ok"], "⚪")


def _probe(type_: str, base_url: str, key: str | None, conn_id: str | None) -> dict:
    """llm dict for testing: a typed key wins over the stored one."""
    c = cs.get_connection(conn_id) if conn_id else None
    secret = key or (cs._secret(conn_id) if conn_id else None)
    return {"type": type_, "conn_id": f"probe-{conn_id or 'new'}", "conn_rev": time.time(),
            "base_url": base_url if lp.TYPES[type_]["url_editable"] else (c or {}).get("base_url", ""),
            "api_key": secret, "model": ""}


def _models_tab(me: str, engine) -> None:
    llm = current_llm(engine)
    _show_flash()
    st.markdown(f"Answers now come from **{llm.get('conn_name', 'Local (vLLM)')}**, model `{llm['model']}`.")
    if not cs.can_store_keys():
        st.warning(
            "API keys cannot be saved yet: the server has no valid GPT4YOUTH_SECRET_KEY. Ask the server "
            "admin to generate one with `python3 -c \"from cryptography.fernet import Fernet; "
            "print(Fernet.generate_key().decode())\"`, add it to .env and restart the app.")

    _defaults_section(me, engine, llm)
    st.divider()
    st.subheader("Connections")
    st.caption("Keys are encrypted in the database and never shown again after saving.")
    for c in cs.list_connections():
        _connection_card(me, c, engine)
    st.divider()
    _add_connection(me)


def _defaults_section(me: str, engine, llm: dict) -> None:
    st.subheader("Model for users")
    avail = cs.available_models()
    if not avail:
        st.caption("No models enabled yet.")
        return
    labels = [f"{m['conn_name']} · {m['label'] or m['model']}" for m in avail]
    cur = next((i for i, m in enumerate(avail)
                if m["conn_id"] == llm.get("conn_id") and m["model"] == llm["model"]), 0)
    pick = st.selectbox("Answer users with", range(len(avail)), index=cur, format_func=lambda i: labels[i])
    d = cs.get_defaults()
    helpers = st.radio(
        "Query rewriting and chat titles", ["local", "same"],
        index=0 if d.get("helpers", "local") == "local" else 1, horizontal=True,
        format_func=lambda h: "Local model (free, stays on the server)" if h == "local"
        else "Same model as the answers")
    fallbacks = d.get("claude_fallbacks", True)
    if avail[pick]["type"] == "anthropic":
        fallbacks = st.checkbox(
            "Retry declined answers on another Claude model", value=fallbacks,
            help="Anthropic's server-side fallback: if the model declines, the API reruns the request "
                 "on a fallback Claude model in the same call.")
    if lp.TYPES[avail[pick]["type"]]["external"]:
        st.info("With an external provider, each question, the retrieved document passages and the "
                "recent conversation are sent to that company. Check this fits the project's privacy "
                "notice and data processing terms.")
    if st.button("Use this for everyone", type="primary"):
        cs.set_defaults(me, {"conn_id": avail[pick]["conn_id"], "model": avail[pick]["model"],
                             "helpers": helpers, "claude_fallbacks": fallbacks})
        _flash("success", "Saved. New answers use this model from now on.")
        st.rerun()


def _connection_card(me: str, c: dict, engine) -> None:
    t = c["type"]
    spec = lp.TYPES[t]
    with st.expander(f"{_icon(c)} {c['name']}  ·  {spec['label']}  ·  {cs.key_status(c)}"):
        if c["last_test_at"]:
            st.caption(f"Last test {_fmt(c['last_test_at'])}: {c['last_test_msg']}")
        k = c["id"]
        name = st.text_input("Name", c["name"], key=f"cn_{k}", disabled=t == "local")
        url = c["base_url"]
        if spec["url_editable"]:
            url = st.text_input("Endpoint URL", c["base_url"], key=f"cu_{k}",
                                placeholder="https://example.org/v1")
        enabled = st.toggle("Enabled", bool(c["enabled"]), key=f"ce_{k}", disabled=t == "local")
        key = None
        if t != "local":
            key = st.text_input("New API key", type="password", key=f"ck_{k}_{_nonce(k)}",
                                placeholder="Leave empty to keep the current key",
                                disabled=not cs.can_store_keys()) or None
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Test connection", key=f"ct_{k}", use_container_width=True):
            ok, msg, models = lp.test_connection(_probe(t, url, key, k))
            cs.record_test(k, ok, msg)
            st.session_state[f"fetched_{k}"] = models
            (st.success if ok else st.error)(msg)
        if t != "local" and b2.button("Save", key=f"cs_{k}", use_container_width=True, type="primary"):
            if key:
                ok, msg, models = lp.test_connection(_probe(t, url, key, k))
                if not ok:
                    st.error(f"Not saved: the new key failed its test. {msg}")
                    return
                st.session_state[f"fetched_{k}"] = models
                cs.record_test(k, ok, msg)
            cs.save_connection(me, k, name, t, url, key, enabled)
            _reset(k)
            _flash("success", f"Saved {name}.")
            st.rerun()
        if c["key_source"] == "db" and b3.button("Remove key", key=f"cr_{k}", use_container_width=True):
            cs.remove_key(me, k)
            _flash("info", f"Key removed from {c['name']}.")
            st.rerun()
        if t != "local" and b4.button("Delete", key=f"cd_{k}", use_container_width=True):
            cs.delete_connection(me, k)
            _flash("info", f"Deleted {c['name']}.")
            st.rerun()
        _models_editor(me, c, engine)


def _models_editor(me: str, c: dict, engine) -> None:
    k = c["id"]
    st.markdown("**Models offered from this connection**")
    current = cs.list_models(k)
    fetched = st.session_state.get(f"fetched_{k}", [])
    known = {m["model"] for m in current}
    choices = [m for m in dict.fromkeys(lp.TYPES[c["type"]]["suggested"] + fetched) if m not in known]
    n = _nonce(f"models_{k}")
    add = st.multiselect("Add models", choices, key=f"ma_{k}_{n}",
                         help="Run 'Test connection' to load the full list from the provider.")
    other = st.text_input("Or type a model id", key=f"mo_{k}_{n}").strip()
    rows = current + [{"model": m, "label": None, "enabled": 1, "max_tokens": None,
                       "temperature": None, "effort": None} for m in add + ([other] if other else [])
                      if m not in known]
    if not rows:
        st.caption("No models yet.")
        return
    is_claude = c["type"] == "anthropic"
    edited = st.data_editor(
        [{"Offer": bool(r["enabled"]), "Model": r["model"], "Display name": r["label"] or "",
          "Max answer tokens": r["max_tokens"],
          ("Effort" if is_claude else "Temperature"): (r["effort"] or "") if is_claude else r["temperature"]}
         for r in rows],
        key=f"me_{k}_{n}", hide_index=True, use_container_width=True, disabled=["Model"],
        column_config={
            "Max answer tokens": st.column_config.NumberColumn(min_value=256, max_value=64000, step=256,
                                                               help="Empty = the app default"),
            "Temperature": st.column_config.NumberColumn(min_value=0.0, max_value=1.5, step=0.05,
                                                         help="Empty = the app default"),
            "Effort": st.column_config.SelectboxColumn(options=lp.CLAUDE_EFFORTS,
                                                       help="Empty = the API default"),
        })
    m1, m2, m3 = st.columns([1, 1.4, 1])
    if m1.button("Save models", key=f"ms_{k}", use_container_width=True):
        cs.set_models(me, k, [{
            "model": e["Model"], "label": e["Display name"] or None, "enabled": e["Offer"],
            "max_tokens": int(e["Max answer tokens"]) if e["Max answer tokens"] else None,
            "temperature": None if is_claude else e.get("Temperature"),
            "effort": e.get("Effort") if is_claude else None} for e in edited])
        _reset(f"models_{k}")
        _flash("success", f"Models saved for {c['name']}.")
        st.rerun()
    pick = m2.selectbox("Model to test", [r["model"] for r in rows], key=f"mt_{k}",
                        label_visibility="collapsed")
    if m3.button("Test model", key=f"mtb_{k}", use_container_width=True):
        probe = {**engine.default_llm, **_probe(c["type"], c["base_url"], None, k), "model": pick,
                 "temperature": None if is_claude else 0.0}
        with st.spinner("Sending a short test message..."):
            ok, msg = lp.test_model(probe)
        (st.success if ok else st.error)(msg)


def _add_connection(me: str) -> None:
    st.subheader("Add a connection")
    types = [t for t in lp.TYPES if t != "local"]
    t = st.selectbox("Provider", types, format_func=lambda x: lp.TYPES[x]["label"], key="new_type")
    name = st.text_input("Name", lp.TYPES[t]["label"], key=f"new_name_{t}_{_nonce('new')}")
    url = ""
    if lp.TYPES[t]["url_editable"]:
        url = st.text_input("Endpoint URL", key=f"new_url_{_nonce('new')}", placeholder="https://example.org/v1")
    else:
        st.caption(f"Endpoint: {lp.TYPES[t]['default_url']}")
    n = _nonce("new")
    key = st.text_input("API key", type="password", key=f"new_key_{t}_{n}", disabled=not cs.can_store_keys())
    need = lp.TYPES[t]["needs_key"]
    if st.button("Test and save", type="primary",
                 disabled=(need and not key) or (lp.TYPES[t]["url_editable"] and not url)):
        ok, msg, models = lp.test_connection(_probe(t, url, key, None))
        if not ok:
            st.error(f"Not saved. {msg}")
            return
        new_id = cs.save_connection(me, None, name, t, url, key or None, True)
        cs.record_test(new_id, ok, msg)
        st.session_state[f"fetched_{new_id}"] = models
        _reset("new")
        _flash("success", f"{msg} Saved as \"{name}\". Open it under Connections to choose which models to offer.")
        st.rerun()


# --- Assistant: instructions and search settings ---------------------------------------

def _version_label(v: dict, live: int) -> str:
    who = v["created_by"].split("@")[0]
    note = f" · {v['note']}" if v["note"] else ""
    return f"Version {v['id']}{' (live)' if v['id'] == live else ''} · {_fmt(v['created_at'])} · {who}{note}"


def _collect_answer(engine, prompt: str, profile: dict) -> tuple[str, list, dict]:
    llm = current_llm(engine)
    msgs = [{"role": "system", "content": profile["system_instructions"]},
            {"role": "user", "content": prompt}]
    stream, sources = engine.get_llm_response_with_sources(msgs, prompt, llm, profile)
    text = "".join(stream)
    return text, sources, stream.meta


def _assistant_tab(me: str, engine) -> None:
    factory = engine.default_profile
    versions = ps.list_versions()
    live = ps.live_id()
    _show_flash("assistant")
    lv = next((v for v in versions if v["id"] == live), None)
    if lv:
        st.markdown(f"Users get **version {live}**, published settings saved {_fmt(lv['created_at'])} "
                    f"by {lv['created_by']}.")
    st.caption("Change a copy of any version, try it against the live one, save it as a new version, "
               "then publish. Publishing an older version undoes later changes.")

    pending = st.session_state.pop("pv_next_base", None)
    if pending is not None:
        st.session_state["pv_base"] = pending
    ids = [v["id"] for v in versions]
    if st.session_state.get("pv_base") not in ids:
        st.session_state["pv_base"] = live
    base = st.selectbox("Start from", ids, key="pv_base",
                        format_func=lambda i: _version_label(next(v for v in versions if v["id"] == i), live))
    data = {**factory, **(ps.get_version(base) or {})}
    n = _nonce("profile")
    k = f"{base}_{n}"

    draft = {}
    st.subheader("Instructions")
    heights = {"system_instructions": 420, "answer_guidance": 260}
    for f, (label, help_) in ps.TEXT_FIELDS.items():
        draft[f] = st.text_area(label, data[f], height=heights.get(f, 120), help=help_, key=f"pf_{f}_{k}")

    st.subheader("Search and memory")
    cols = st.columns(2)
    for i, (f, (label, lo, hi, help_)) in enumerate(ps.NUMBER_FIELDS.items()):
        draft[f] = int(cols[i % 2].number_input(label, min_value=lo, max_value=hi, value=int(data[f]),
                                                step=1, help=help_ or None, key=f"pf_{f}_{k}"))
    for f, (label, _) in ps.SWITCH_FIELDS.items():
        draft[f] = st.toggle(label, bool(data[f]), key=f"pf_{f}_{k}")

    errs = ps.validate(draft)
    for e in errs:
        st.error(e)
    changed = ps.diff(data, draft)
    st.caption(f"{len(changed)} setting(s) changed from version {base}." if changed
               else f"No changes from version {base}.")

    st.subheader("Try it")
    q = st.text_area("Test question", key="pv_q", height=80,
                     placeholder="For example: a 90-minute workshop on online hate speech for 15 year olds")
    llm = current_llm(engine)
    if lp.TYPES[llm["type"]]["external"]:
        st.caption(f"Answers come from {llm.get('conn_name')} ({llm['model']}), so each test is billed "
                   "by that provider (two answers per test).")
    if st.button("Compare with the live version", disabled=not q.strip() or bool(errs)):
        live_p = ps.live(factory)
        c1, c2 = st.columns(2)
        for col, title, prof in ((c1, f"Live (version {live})", live_p), (c2, "These settings", draft)):
            with col:
                st.markdown(f"**{title}**")
                with st.spinner("Answering..."):
                    try:
                        text, sources, meta = _collect_answer(engine, q.strip(), prof)
                    except Exception as e:
                        st.error(f"Could not answer: {lp.scrub(str(e))[:300]}")
                        continue
                st.markdown(text)
                st.caption("Sources: " + "; ".join(s["title"] for s in sources) if sources
                           else "No sources retrieved.")
                st.caption(f"{meta.get('latency_ms', 0) / 1000:.1f} s · "
                           f"{meta.get('input_tokens')} in / {meta.get('output_tokens')} out tokens")

    st.subheader("Save and publish")
    note = st.text_input("What changed (shown in the version list)", key=f"pf_note_{k}", max_chars=200)
    b1, b2 = st.columns(2)
    if b1.button("Save as a new version", type="primary", disabled=not changed or bool(errs),
                 use_container_width=True):
        vid, problems = ps.save_version(me, draft, note, factory)
        if problems:
            for e in problems:
                st.error(e)
        else:
            _reset("profile")
            st.session_state["pv_next_base"] = vid
            _flash("success", f"Saved as version {vid}. Users still get version {live} until you publish it.", "assistant")
            st.rerun()
    if b2.button(f"Publish version {base}", disabled=base == live or bool(changed),
                 use_container_width=True,
                 help="Unsaved changes must be saved first." if changed else None):
        err = ps.publish(me, base)
        if err:
            st.error(err)
        else:
            _flash("success", f"Version {base} is live. New answers use it from now on.", "assistant")
            st.rerun()

    st.subheader("Compare versions")
    c1, c2 = st.columns(2)
    a = c1.selectbox("From", ids, index=min(1, len(ids) - 1), key="pv_cmp_a",
                     format_func=lambda i: f"Version {i}")
    b = c2.selectbox("To", ids, index=0, key="pv_cmp_b", format_func=lambda i: f"Version {i}")
    d = ps.diff({**factory, **(ps.get_version(a) or {})}, {**factory, **(ps.get_version(b) or {})})
    if not d:
        st.caption("No differences.")
    for label, change in d:
        st.markdown(f"**{label}**")
        st.code(change, language="diff")


# --- Usage ---------------------------------------------------------------------------

def _usage_tab() -> None:
    days = st.segmented_control("Period", [7, 30, 90], default=30, format_func=lambda d: f"{d} days")
    data = access.usage_overview(days or 30)
    u = data["users"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Approved users", u.get("approved", 0))
    m2.metric("Waiting", u.get("pending", 0))
    m3.metric("Conversations (all time)", data["totals"]["conversations"])
    m4.metric("Questions (all time)", data["totals"]["questions"])

    st.subheader("Questions per day")
    if data["per_day"]:
        st.bar_chart({r["day"]: r["questions"] for r in data["per_day"]}, y_label="Questions")
    else:
        st.caption("No questions in this period.")

    st.subheader("Answers by model")
    if data["per_model"]:
        st.dataframe([{
            "Provider": r["provider"], "Model": r["model"], "Answers": r["answers"],
            "Errors": r["errors"], "Input tokens": r["input_tokens"],
            "Output tokens": r["output_tokens"], "Average time (s)":
                round((r["avg_latency_ms"] or 0) / 1000, 1),
        } for r in data["per_model"]], use_container_width=True, hide_index=True)
        st.caption("Token counts come from the provider. Use them with the provider's price list "
                   "to estimate cost.")
    else:
        st.caption("No answers recorded yet (recording starts with this version).")

    st.subheader("Most active users")
    top = [{"User": r["user_id"], "Questions": r["questions"],
            "Last question": _fmt(r["last_question"])} for r in data["top_users"]]
    st.dataframe(top, use_container_width=True, hide_index=True)

    st.subheader("Downloads")
    st.caption(f"The last {days or 30} days, as CSV files that open in Excel. Times are Athens time.")
    d = days or 30
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        console.csv_download("Questions per day", [{"Day": "/".join(reversed(r["day"].split("-"))),
                             "Questions": r["questions"],
                             "Active users": r["active_users"]} for r in data["per_day"]],
                             f"gpt4youth-questions-per-day-{d}d.csv", "csv_day")
    with c2:
        console.csv_download("Answers by model", [{
            "Provider": r["provider"], "Model": r["model"], "Answers": r["answers"],
            "Errors": r["errors"], "Input tokens": r["input_tokens"],
            "Output tokens": r["output_tokens"],
            "Average time (s)": round((r["avg_latency_ms"] or 0) / 1000, 1)} for r in data["per_model"]],
            f"gpt4youth-answers-by-model-{d}d.csv", "csv_model")
    with c3:
        console.csv_download("Most active users", top, f"gpt4youth-active-users-{d}d.csv", "csv_users")
    with c4:
        console.csv_download("Every answer", [{
            "When": _fmt(r["ts"]), "User": r["user_id"], "Conversation": r["conversation_id"] or "",
            "Provider": r["provider"], "Model": r["model"], "Input tokens": r["input_tokens"],
            "Output tokens": r["output_tokens"], "Seconds": round((r["latency_ms"] or 0) / 1000, 1),
            "Answered": "yes" if r["ok"] else "no"} for r in access.usage_rows(d)],
            f"gpt4youth-answers-{d}d.csv", "csv_all")


def _audit_tab() -> None:
    rows = [{"When": _fmt(r["ts"]), "Who": r["actor"], "Action": r["action"],
             "User": r["target"] or "", "Detail": r["detail"] or ""} for r in access.recent_audit()]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    console.csv_download("Download the last 200 entries (CSV)", rows, "gpt4youth-activity-log.csv",
                         "csv_audit")


def render(me: str, engine, role: str = "admin") -> None:
    st.title("Admin")
    if role == "editor":
        t_assist, t_lib, t_texts = st.tabs(["Assistant", "Library", "Site texts"])
        with t_assist:
            _assistant_tab(me, engine)
        with t_lib:
            library_tab(me, role)
        with t_texts:
            console.site_texts_tab(me)
        return
    if role != "admin":
        st.stop()
    pending = access.count_pending()
    (t_users, t_model, t_assist, t_lib, t_texts, t_fb, t_quality, t_usage, t_log) = st.tabs(
        [f"Users ({pending} waiting)" if pending else "Users", "Models", "Assistant", "Library",
         "Site texts", "Feedback", "Quality", "Usage", "Activity log"])
    with t_users:
        _users_tab(me)
    with t_model:
        _models_tab(me, engine)
    with t_assist:
        _assistant_tab(me, engine)
    with t_lib:
        library_tab(me, role)
    with t_texts:
        console.site_texts_tab(me)
    with t_fb:
        console.feedback_tab()
    with t_quality:
        console.quality_tab(me, engine, current_llm)
    with t_usage:
        _usage_tab()
    with t_log:
        _audit_tab()
