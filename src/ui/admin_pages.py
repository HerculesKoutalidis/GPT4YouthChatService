"""
admin_pages.py: the admin area, one page at a time, chosen from a grouped menu in the
sidebar (People, Assistant, Content, Reports).

Rendered by chatbot_backend.py only for role 'admin' (every page) or 'editor'
(Instructions and search, Library, Site texts); every action re-checks that on the same
script run. Each page runs as a fragment, so a click on a page redraws only that page.
"""

from __future__ import annotations

import time

import streamlit as st

import access_store as access
import console_pages as console
import timefmt
import connection_store as cs
import profile_store as ps
import retention
from library_pages import library_tab
from src.engine import llm_providers as lp



def _fmt(ts) -> str:
    return timefmt.fmt(ts)


def current_llm(engine) -> dict:
    """The model answering users now (admin default, else config.yaml)."""
    return cs.current_llm(engine.default_llm)


def _hold(key: str, options) -> None:
    """Keep a selectbox on its current choice when its options or their labels
    change. Streamlit then treats it as a new widget and would reset it."""
    if st.session_state.get(key) in options:
        st.session_state[key] = st.session_state[key]


def _opened(k: str) -> bool:
    return k in st.session_state.get("conn_open", set())


def _keep_open(k: str) -> None:
    """A connection card closes when its title changes (test result, name, key);
    cards that were just used are drawn open."""
    st.session_state["conn_open"] = st.session_state.get("conn_open", set()) | {k}


# --- Users -----------------------------------------------------------------------
# One table to search and filter. Selecting rows opens a panel below it: one person's
# details and actions, or actions for several people at once. Actions run as button
# callbacks, before the page is drawn, so each click draws the page once.

STATUS_LABELS = {"pending": "Waiting", "approved": "Approved", "revoked": "Blocked"}
ROLE_LABELS = {"user": "User", "editor": "Editor (assistant settings)", "admin": "Admin (everything)"}
STATUS_FILTERS = {"All statuses": None, "Waiting": "pending", "Approved": "approved",
                  "Blocked": "revoked", "Not signed in yet": "unused"}


def _status_label(u: dict) -> str:
    s = STATUS_LABELS.get(u["status"], u["status"])
    return s + (", not signed in yet" if u["last_seen"] is None else "")


def _users_flash(kind: str, msg: str) -> None:
    st.session_state.setdefault("users_flash", []).append((kind, msg))


def _after_user_change() -> None:
    # The waiting count in the menu is drawn outside this page: redraw everything once.
    st.session_state["admin_full_rerun"] = True


def _change_status(targets: list[str], status: str, me: str) -> None:
    before = {u["user_id"]: u for u in access.list_users()}
    done, errors = access.set_status_many(targets, status, me)
    was_waiting = all(before.get(t, {}).get("status") == "pending" for t in done)
    verb = "Approved" if status == "approved" else ("Declined" if was_waiting else "Blocked")
    if done:
        _users_flash("success", f"{verb} {len(done)}: " + ", ".join(done))
    for e in errors:
        _users_flash("error", e)
    if status == "approved":
        # People who signed up and waited (or were blocked) get an email; pre-approved
        # addresses that have never signed in do not.
        notify = [t for t in done if before.get(t, {}).get("status") != "approved"
                  and before.get(t, {}).get("last_seen") is not None]
        if notify:
            if retention.notify_approved(notify, me):
                _users_flash("info", f"An email telling them they can start is on its way to {len(notify)}. "
                                     "The activity log shows whether the mail server accepted it.")
            else:
                _users_flash("warning", "No email was sent: the server's mail settings are missing.")
    _after_user_change()


def _change_role(targets: list[str], key: str, me: str) -> None:
    role = st.session_state.get(key)
    done, errors = access.set_role_many(targets, role, me)
    if done:
        _users_flash("success", f"{ROLE_LABELS[role].split(' (')[0]} role set for {len(done)}: " + ", ".join(done))
    for e in errors:
        _users_flash("error", e)


def _withdraw(target: str, me: str) -> None:
    err = access.remove_preapproval(target, me)
    if err:
        _users_flash("error", err)
    else:
        _users_flash("success", f"Pre-approval of {target} withdrawn.")
        st.session_state["u_sel"] = [u for u in st.session_state.get("u_sel", []) if u != target]
    _after_user_change()


def _delete(target: str, me: str, key: str) -> None:
    if (st.session_state.get(key) or "").strip() != "DELETE":
        _users_flash("error", "Type DELETE to confirm.")
        return
    kind, msg = retention.delete_account_now(target, me)
    _users_flash(kind, msg)
    if kind != "error":
        st.session_state["u_sel"] = [u for u in st.session_state.get("u_sel", []) if u != target]
    _after_user_change()


def _clear_selection() -> None:
    st.session_state["u_sel"] = []


@st.dialog("Add people", width="large")
def _add_people(me: str) -> None:
    st.caption("People with these addresses get in as soon as they first sign in, without waiting "
               "for approval. Gmail users sign in with Google; others register once with that "
               "address and confirm it by email. Nothing is sent to them: tell them yourself.")
    with st.form("preapprove", border=False):
        text = st.text_area("Email addresses", height=140,
                            placeholder="One per line, or separated by commas. You can paste "
                                        "addresses straight from an email.")
        c1, c2 = st.columns(2)
        role = c1.selectbox("Role", access.ROLES, format_func=ROLE_LABELS.get)
        note = c2.text_input("Note (optional)", max_chars=200, placeholder="For example: Info Front partners")
        if st.form_submit_button("Pre-approve", type="primary", icon=":material/how_to_reg:"):
            valid, invalid = access.parse_emails(text)
            if valid:
                res = access.preapprove(valid, role, me, note)
                if res["added"]:
                    _users_flash("success", f"Pre-approved {len(res['added'])}: " + ", ".join(res["added"]))
                if res["approved"]:
                    _users_flash("success", "Already known, now approved: " + ", ".join(res["approved"]))
                if res["unchanged"]:
                    _users_flash("info", "Already approved: " + ", ".join(res["unchanged"]))
            if invalid:
                _users_flash("warning", "Not valid addresses, skipped: " + ", ".join(invalid))
            if not valid and not invalid:
                st.warning("No email addresses found.")
                return
            st.rerun()


@st.fragment
def _users_page(me: str, engine, role: str) -> None:
    if st.session_state.pop("admin_full_rerun", False):
        st.rerun()
    box = st.container()  # messages, always in the same place
    for kind, msg in st.session_state.pop("users_flash", []):
        getattr(box, kind)(msg)
    users = access.list_users()
    by_id = {u["user_id"]: u for u in users}
    env_admins = access.env_admins()
    pending = [u for u in users if u["status"] == "pending"]
    counts = {s: sum(1 for u in users if u["status"] == s) for s in STATUS_LABELS}

    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.caption(f"{counts['approved']} approved, {counts['pending']} waiting, {counts['revoked']} blocked.")
    if c2.button("Add people", icon=":material/person_add:", width="stretch",
                 help="Pre-approve email addresses, so those people get in without waiting."):
        _add_people(me)

    if pending:
        st.subheader(f"Waiting for approval ({len(pending)})")
        ev = st.dataframe(
            [{"User": u["user_id"], "Signed up": _fmt(u["created_at"]),
              "Note": (u.get("note") or "").capitalize() if (u.get("note") or "") != "signed up" else ""}
             for u in pending],
            hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
            key=f"pending_tbl_{len(pending)}_{pending[0]['user_id']}")
        chosen = [pending[i]["user_id"] for i in ev.selection.rows if i < len(pending)]
        b1, b2, b3 = st.columns(3)
        b1.button(f"Approve selected ({len(chosen)})", type="primary", disabled=not chosen,
                  width="stretch", on_click=_change_status, args=(chosen, "approved", me),
                  icon=":material/check:")
        b2.button(f"Decline selected ({len(chosen)})", disabled=not chosen, width="stretch",
                  on_click=_change_status, args=(chosen, "revoked", me), icon=":material/block:")
        b3.button(f"Approve all {len(pending)}", width="stretch", icon=":material/done_all:",
                  on_click=_change_status, args=([u["user_id"] for u in pending], "approved", me))

    st.subheader("All users")
    f1, f2, f3 = st.columns([2.2, 1.2, 1])
    q = (f1.text_input("Search", placeholder="Search by email address", key="u_q",
                       label_visibility="collapsed") or "").strip().lower()
    status = STATUS_FILTERS[f2.selectbox("Status", list(STATUS_FILTERS), key="u_status",
                                         label_visibility="collapsed")]
    role_f = f3.selectbox("Role", [None, *access.ROLES], key="u_role", label_visibility="collapsed",
                          format_func=lambda r: "Any role" if r is None else ROLE_LABELS[r].split(" (")[0])
    rows = [u for u in users
            if (not q or q in u["user_id"].lower())
            and (status is None or (u["last_seen"] is None if status == "unused" else u["status"] == status))
            and (role_f is None or u["role"] == role_f)]
    if not rows:
        st.caption("Nobody matches." if users else "No users yet.")
    else:
        ids = [u["user_id"] for u in rows]
        table_key = f"users_tbl_{q}_{status}_{role_f}"

        def _picked() -> None:
            # Runs only when rows are clicked. The table forgets its selection whenever
            # a value in it changes, so the selected people are kept here.
            sel = st.session_state[table_key].selection.rows
            st.session_state["u_sel"] = [ids[i] for i in sel if i < len(ids)]

        st.dataframe(
            [{"User": u["user_id"], "Status": _status_label(u),
              "Role": ROLE_LABELS[u["role"]].split(" (")[0]
                      + (" (server config)" if u["user_id"].lower() in env_admins else ""),
              "Conversations": u["conversations"], "Questions": u["questions"],
              "Last seen": _fmt(u["last_seen"]), "Added": _fmt(u["created_at"]),
              "Decided by": u["decided_by"] or ""} for u in rows],
            hide_index=True, width="stretch", on_select=_picked, selection_mode="multi-row",
            key=table_key)
        st.caption(f"{len(rows)} of {len(users)} shown. Select one row to see and change a person, "
                   "or several to change them together.")

    chosen = [by_id[i] for i in st.session_state.get("u_sel", []) if i in by_id]
    if len(chosen) == 1:
        _user_panel(me, chosen[0], env_admins)
    elif chosen:
        _bulk_panel(me, chosen)


def _user_panel(me: str, u: dict, env_admins: set[str]) -> None:
    uid = u["user_id"]
    fixed = uid.lower() in env_admins
    with st.container(border=True, key="user_detail"):
        h, x = st.columns([6, 1], vertical_alignment="center")
        h.markdown(f"#### {uid}")
        x.button("Close", key="u_close", on_click=_clear_selection, width="stretch")
        bits = [_status_label(u), ROLE_LABELS[u["role"]] + (" (server config)" if fixed else ""),
                f"{u['conversations']} conversations", f"{u['questions']} questions"]
        st.caption(" · ".join(bits))
        facts = [f"Added {_fmt(u['created_at'])}"]
        if u["last_seen"]:
            facts.append(f"last seen {_fmt(u['last_seen'])}")
        if u["decided_by"]:
            facts.append(f"decided by {u['decided_by']} on {_fmt(u['decided_at'])}")
        st.caption(", ".join(facts) + ".")
        if u.get("note") and u["note"] != "signed up":
            st.caption(f"Note: {u['note']}")

        b1, b2, b3, b4 = st.columns([1, 1, 1.4, 1], vertical_alignment="bottom")
        b1.button("Approve", key="u_ap", type="primary", width="stretch", icon=":material/check:",
                  disabled=u["status"] == "approved", on_click=_change_status, args=([uid], "approved", me))
        b2.button("Block", key="u_bl", width="stretch", icon=":material/block:",
                  disabled=u["status"] == "revoked" or fixed or uid == me,
                  on_click=_change_status, args=([uid], "revoked", me))
        rk = f"u_role_{uid}"
        b3.selectbox("Role", access.ROLES, index=access.ROLES.index(u["role"]), key=rk,
                     format_func=ROLE_LABELS.get, label_visibility="collapsed",
                     disabled=fixed or u["status"] != "approved")
        b4.button("Set role", key="u_setrole", width="stretch",
                  disabled=fixed or st.session_state.get(rk, u["role"]) == u["role"],
                  on_click=_change_role, args=([uid], rk, me))
        if u["status"] != "approved" and not fixed:
            st.caption("Approve the person before giving them the Editor or Admin role.")

        c1, c2 = st.columns(2)
        if u["last_seen"] is None:
            c1.button("Withdraw the pre-approval", key="u_unpre", icon=":material/person_remove:",
                      on_click=_withdraw, args=(uid, me),
                      help="This address was pre-approved and has not signed in yet.")
        else:
            with c1.popover("Delete account", icon=":material/delete:", disabled=fixed or uid == me):
                st.write("Deletes this person's account, conversations and usage records now, and "
                         "their sign-in account, as on an erasure request. Their ratings stay, "
                         "without the email address. This cannot be undone. If they sign in again "
                         "they start as a new, waiting account.")
                dk = f"u_del_{uid}"
                st.text_input("Type DELETE to confirm", key=dk)
                st.button("Delete now", key="u_del_btn", type="primary", on_click=_delete,
                          args=(uid, me, dk))
        with st.expander("Recent activity log entries"):
            log = access.audit_for(uid, 15)
            if log:
                st.dataframe([{"When": _fmt(r["ts"]), "Who": r["actor"], "Action": r["action"],
                               "Detail": r["detail"] or ""} for r in log],
                             hide_index=True, width="stretch")
            else:
                st.caption("No entries.")


def _bulk_panel(me: str, chosen: list[dict]) -> None:
    ids = [u["user_id"] for u in chosen]
    with st.container(border=True, key="user_bulk"):
        h, x = st.columns([6, 1], vertical_alignment="center")
        h.markdown(f"#### {len(ids)} people selected")
        x.button("Clear", key="u_clear", on_click=_clear_selection, width="stretch")
        st.caption(", ".join(ids))
        b1, b2, b3, b4 = st.columns([1, 1, 1.4, 1], vertical_alignment="bottom")
        b1.button("Approve all", key="ub_ap", type="primary", width="stretch", icon=":material/check:",
                  on_click=_change_status, args=(ids, "approved", me))
        b2.button("Block all", key="ub_bl", width="stretch", icon=":material/block:",
                  on_click=_change_status, args=(ids, "revoked", me))
        b3.selectbox("Role", access.ROLES, key="ub_role", format_func=ROLE_LABELS.get,
                     label_visibility="collapsed")
        b4.button("Set role", key="ub_setrole", width="stretch", on_click=_change_role,
                  args=(ids, "ub_role", me))
        st.caption("Server-config admins and your own account are skipped where a change "
                   "would remove access.")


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
    with st.expander(f"{_icon(c)} {c['name']}  ·  {spec['label']}  ·  {cs.key_status(c)}",
                     expanded=_opened(c["id"])):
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
        if b1.button("Test connection", key=f"ct_{k}", width="stretch"):
            ok, msg, models = lp.test_connection(_probe(t, url, key, k))
            cs.record_test(k, ok, msg)
            _keep_open(k)
            st.session_state[f"fetched_{k}"] = models
            (st.success if ok else st.error)(msg)
        if t != "local" and b2.button("Save", key=f"cs_{k}", width="stretch", type="primary"):
            if key:
                ok, msg, models = lp.test_connection(_probe(t, url, key, k))
                if not ok:
                    st.error(f"Not saved: the new key failed its test. {msg}")
                    return
                st.session_state[f"fetched_{k}"] = models
                cs.record_test(k, ok, msg)
            cs.save_connection(me, k, name, t, url, key, enabled)
            _keep_open(k)
            _reset(k)
            _flash("success", f"Saved {name}.")
            st.rerun()
        if c["key_source"] == "db" and b3.button("Remove key", key=f"cr_{k}", width="stretch"):
            cs.remove_key(me, k)
            _keep_open(k)
            _flash("info", f"Key removed from {c['name']}.")
            st.rerun()
        if t != "local" and b4.button("Delete", key=f"cd_{k}", width="stretch"):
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
    is_local = c["type"] == "local"

    def _row(r):
        row = {"Offer": bool(r["enabled"]), "Model": r["model"], "Display name": r["label"] or "",
               "Max answer tokens": r["max_tokens"],
               ("Effort" if is_claude else "Temperature"): (r["effort"] or "") if is_claude else r["temperature"]}
        if is_local:
            row["Think before answering"] = r["effort"] == lp.THINK_EFFORT
        return row

    edited = st.data_editor(
        [_row(r) for r in rows],
        key=f"me_{k}_{n}", hide_index=True, width="stretch", disabled=["Model"],
        column_config={
            "Max answer tokens": st.column_config.NumberColumn(min_value=256, max_value=64000, step=256,
                                                               help="Empty = the app default"),
            "Temperature": st.column_config.NumberColumn(min_value=0.0, max_value=1.5, step=0.05,
                                                         help="Empty = the app default"),
            "Effort": st.column_config.SelectboxColumn(options=lp.CLAUDE_EFFORTS,
                                                       help="Empty = the API default"),
            "Think before answering": st.column_config.CheckboxColumn(
                help="The model reasons before it answers. In tests on 28/11/2026 this, together with "
                     "8 sections per answer (up to 4 per document), removed confidently wrong figures, "
                     "but answers take about twice as long. Users see only the answer."),
        })
    if is_local:
        st.caption("Thinking works best with more sections per answer: set them on the Assistant tab "
                   "(8 sections, up to 4 from one document).")
    m1, m2, m3 = st.columns([1, 1.4, 1])
    if m1.button("Save models", key=f"ms_{k}", width="stretch"):
        cs.set_models(me, k, [{
            "model": e["Model"], "label": e["Display name"] or None, "enabled": e["Offer"],
            "max_tokens": int(e["Max answer tokens"]) if e["Max answer tokens"] else None,
            "temperature": None if is_claude else e.get("Temperature"),
            "effort": e.get("Effort") if is_claude else
                      (lp.THINK_EFFORT if is_local and e.get("Think before answering") else None)}
            for e in edited])
        _reset(f"models_{k}")
        _flash("success", f"Models saved for {c['name']}.")
        st.rerun()
    pick = m2.selectbox("Model to test", [r["model"] for r in rows], key=f"mt_{k}",
                        label_visibility="collapsed")
    if m3.button("Test model", key=f"mtb_{k}", width="stretch"):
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
    _hold("pv_base", ids)  # publishing changes the labels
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
                 width="stretch"):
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
                 width="stretch",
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
        } for r in data["per_model"]], width="stretch", hide_index=True)
        st.caption("Token counts come from the provider. Use them with the provider's price list "
                   "to estimate cost.")
    else:
        st.caption("No answers recorded yet (recording starts with this version).")

    st.subheader("Most active users")
    top = [{"User": r["user_id"], "Questions": r["questions"],
            "Last question": _fmt(r["last_question"])} for r in data["top_users"]]
    st.dataframe(top, width="stretch", hide_index=True)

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
        console.csv_download("Every answer", lambda: [{
            "When": _fmt(r["ts"]), "User": r["user_id"], "Conversation": r["conversation_id"] or "",
            "Provider": r["provider"], "Model": r["model"], "Input tokens": r["input_tokens"],
            "Output tokens": r["output_tokens"], "Seconds": round((r["latency_ms"] or 0) / 1000, 1),
            "Answered": "yes" if r["ok"] else "no"} for r in access.usage_rows(d)],
            f"gpt4youth-answers-{d}d.csv", "csv_all", on_demand=True)


def _audit_tab() -> None:
    q = (st.text_input("Search", placeholder="Search by person, action or detail", key="log_q",
                       label_visibility="collapsed") or "").strip().lower()
    rows = [{"When": _fmt(r["ts"]), "Who": r["actor"], "Action": r["action"],
             "User": r["target"] or "", "Detail": r["detail"] or ""} for r in access.recent_audit()]
    shown = [r for r in rows if not q or q in " ".join(r.values()).lower()]
    st.dataframe(shown, width="stretch", hide_index=True)
    st.caption(f"The last {len(rows)} entries" + (f", {len(shown)} matching." if q else "."))
    console.csv_download("Download the last 200 entries (CSV)", rows, "gpt4youth-activity-log.csv",
                         "csv_audit")


# --- Menu and pages ---------------------------------------------------------------
# Only the open page runs, so a click costs one page, not all of them. The page is kept
# in the web address (?admin=users), so a reload or a bookmark comes back to it.

@st.fragment
def _log_page(me: str, engine, role: str) -> None:
    _audit_tab()


@st.fragment
def _model_page(me: str, engine, role: str) -> None:
    _models_tab(me, engine)


@st.fragment
def _instructions_page(me: str, engine, role: str) -> None:
    _assistant_tab(me, engine)


@st.fragment
def _quality_page(me: str, engine, role: str) -> None:
    console.quality_tab(me, engine, current_llm)


@st.fragment
def _library_page(me: str, engine, role: str) -> None:
    library_tab(me, role)


@st.fragment
def _texts_page(me: str, engine, role: str) -> None:
    console.site_texts_tab(me)


@st.fragment
def _usage_page(me: str, engine, role: str) -> None:
    _usage_tab()


@st.fragment
def _feedback_page(me: str, engine, role: str) -> None:
    console.feedback_tab()


# key, area, label, icon, roles, page function
PAGES = [
    ("users", "People", "Users", ":material/group:", ("admin",), _users_page),
    ("log", "People", "Activity log", ":material/history:", ("admin",), _log_page),
    ("model", "Assistant", "Model", ":material/memory:", ("admin",), _model_page),
    ("instructions", "Assistant", "Instructions and search", ":material/tune:", ("admin", "editor"),
     _instructions_page),
    ("quality", "Assistant", "Quality tests", ":material/fact_check:", ("admin",), _quality_page),
    ("library", "Content", "Library", ":material/library_books:", ("admin", "editor"), _library_page),
    ("texts", "Content", "Site texts and pages", ":material/edit_note:", ("admin", "editor"), _texts_page),
    ("usage", "Reports", "Usage", ":material/bar_chart:", ("admin",), _usage_page),
    ("feedback", "Reports", "Feedback", ":material/thumbs_up_down:", ("admin",), _feedback_page),
]
_BY_KEY = {p[0]: p for p in PAGES}


def _pages_for(role: str) -> list[tuple]:
    return [p for p in PAGES if role in p[4]]


def current_page(role: str, pending: int) -> str:
    """The open admin page: this session's, else the web address's, else Users when
    people are waiting, else the first page the role may see."""
    keys = [p[0] for p in _pages_for(role)]
    cur = st.session_state.get("admin_page")
    if cur not in keys:
        q = st.query_params.get("admin")
        cur = "users" if pending and "users" in keys else (q if q in keys else keys[0])
        st.session_state["admin_page"] = cur
    return cur


def _go(key: str) -> None:
    st.session_state["admin_page"] = key
    st.query_params["admin"] = key


def sidebar_menu(role: str, pending: int) -> str:
    """Grouped page menu, drawn in the sidebar under the Chat/Admin switch."""
    cur = current_page(role, pending)
    with st.container(key="admin_menu"):
        area = None
        for key, a, label, icon, _, _ in _pages_for(role):
            if a != area:
                st.caption(a)
                area = a
            if key == "users" and pending:
                label = f"{label} ({pending} waiting)"
            st.button(label, key=f"menu_{key}", icon=icon, width="stretch",
                      type="primary" if key == cur else "tertiary", on_click=_go, args=(key,))
    return cur


def render(me: str, engine, role: str = "admin", page: str | None = None) -> None:
    if role not in ("admin", "editor"):
        st.stop()
    keys = [p[0] for p in _pages_for(role)]
    page = page if page in keys else keys[0]
    _, _, label, icon, _, fn = _BY_KEY[page]
    st.title(label)
    fn(me, engine, role)
