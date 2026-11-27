"""
admin_pages.py: the admin area (users, model, usage, activity log).

Rendered by chatbot_backend.py only when the logged-in user has role 'admin';
every action re-checks that on the same script run.
"""

from __future__ import annotations

import time
from datetime import datetime

import streamlit as st

import access_store as access
from src.engine import llm_providers as lp

LLM_KEY = "llm"


def _fmt(ts) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M")


def current_llm(engine) -> dict:
    """Admin-chosen model settings layered over config.yaml defaults."""
    saved = access.get_setting(LLM_KEY, {}) or {}
    llm = {**engine.default_llm, "effort": "", "claude_fallbacks": True, **saved}
    # A provider whose key was removed from the server falls back to local.
    if llm["provider"] not in lp.PROVIDERS or not lp.is_configured(llm["provider"]):
        llm = {**engine.default_llm, "effort": "", "claude_fallbacks": True}
    return llm


@st.cache_data(ttl=600, show_spinner=False)
def _models(provider: str) -> tuple[list[str], str]:
    try:
        return lp.list_models(provider), ""
    except Exception as e:
        return [], f"{type(e).__name__}: {str(e)[:200]}"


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
    if b3.button("Make admin", disabled=row["role"] == "admin", use_container_width=True):
        _apply(access.set_role(target, "admin", me))
    if b4.button("Remove admin", disabled=row["role"] != "admin", use_container_width=True):
        _apply(access.set_role(target, "user", me))


def _apply(error: str | None) -> None:
    if error:
        st.error(error)
    else:
        st.rerun()


# --- Model -------------------------------------------------------------------------

def _model_tab(me: str, engine) -> None:
    llm = current_llm(engine)
    info = access.setting_info(LLM_KEY)
    st.markdown(
        f"Answers now come from **{lp.PROVIDERS[llm['provider']]['label']}**, model `{llm['model']}`."
        + (f" Last changed {_fmt(info['updated_at'])} by {info['updated_by']}." if info else
           " These are the defaults from config.yaml.")
    )

    keys = []
    for pid, spec in lp.PROVIDERS.items():
        if spec["env_key"]:
            ok = lp.is_configured(pid)
            keys.append(f"{'✅' if ok else '⚪'} {spec['label']}: "
                        + ("key set" if ok else f"add `{spec['env_key']}` to the server .env"))
    with st.expander("API keys on the server", expanded=False):
        st.markdown("\n\n".join(keys))
        st.caption("Keys live only in the server's .env file and are never stored in the database "
                   "or shown here. After adding one, restart the app container.")

    provider_ids = list(lp.PROVIDERS)
    provider = st.radio(
        "Provider", provider_ids,
        index=provider_ids.index(llm["provider"]),
        format_func=lambda p: lp.PROVIDERS[p]["label"] + ("" if lp.is_configured(p) else "  (no key)"),
        key="adm_provider",
    )
    if not lp.is_configured(provider):
        st.warning(f"Add {lp.PROVIDERS[provider]['env_key']} to the server .env to use this provider.")
        return

    if lp.PROVIDERS[provider]["external"]:
        st.info(
            "With an external provider, each question, the retrieved document passages and the "
            "recent conversation are sent to that company. Check this fits the project's privacy "
            "notice and data processing terms before switching."
        )

    listed, err = _models(provider)
    suggested = lp.PROVIDERS[provider]["suggested"] or ([engine.model_name] if provider == "local" else [])
    options = list(dict.fromkeys(suggested + listed))
    if err:
        st.caption(f"Could not list models ({err}); showing suggestions only.")
    default_model = llm["model"] if provider == llm["provider"] else (options[0] if options else "")
    if default_model and default_model not in options:
        options.insert(0, default_model)
    options.append("Other (type the model id)")
    pick = st.selectbox("Model", options, index=options.index(default_model) if default_model in options else 0,
                        key=f"adm_model_{provider}")
    model = st.text_input("Model id", key=f"adm_model_other_{provider}").strip() \
        if pick.startswith("Other") else pick

    c1, c2 = st.columns(2)
    if provider == "anthropic":
        c1.caption("Claude models choose their own sampling, so temperature is not sent.")
        temperature = None
    else:
        temperature = c1.slider("Temperature", 0.0, 1.5, float(llm.get("temperature") or 0.7), 0.05,
                                help="Lower is more focused, higher is more varied.")
    max_tokens = c2.number_input("Maximum answer length (tokens)", 256, 32000,
                                 int(llm.get("max_tokens") or 4096), 256)

    effort, fallbacks = "", True
    if provider == "anthropic":
        e1, e2 = st.columns(2)
        effort = e1.selectbox(
            "Effort", lp.CLAUDE_EFFORTS, index=lp.CLAUDE_EFFORTS.index(llm.get("effort") or ""),
            format_func=lambda e: e or "API default",
            help="How much the model thinks before answering. Lower is faster and cheaper.")
        fallbacks = e2.checkbox(
            "Retry declined answers on another Claude model", value=bool(llm.get("claude_fallbacks", True)),
            help="Uses Anthropic's server-side fallback: if the model declines, the API reruns the request "
                 "on a fallback Claude model in the same call.")

    helpers = st.radio(
        "Query rewriting and chat titles", ["local", "same"],
        index=0 if llm.get("helpers", "local") == "local" else 1,
        format_func=lambda h: "Local model (free, stays on the server)" if h == "local"
        else "Same model as the answers",
        horizontal=True,
    )

    new = {"provider": provider, "model": model, "temperature": temperature,
           "max_tokens": int(max_tokens), "effort": effort, "claude_fallbacks": fallbacks,
           "helpers": helpers}

    t1, t2, t3 = st.columns(3)
    if t1.button("Test this model", use_container_width=True, disabled=not model):
        with st.spinner("Sending a short test message..."):
            ok, msg = lp.test_connection(new)
        (st.success if ok else st.error)(msg)
    if t2.button("Save and use for everyone", type="primary", use_container_width=True, disabled=not model):
        access.set_setting(LLM_KEY, new, me)
        st.success("Saved. New answers use this model from now on.")
        time.sleep(0.6)
        st.rerun()
    if t3.button("Back to defaults", use_container_width=True):
        access.set_setting(LLM_KEY, {}, me)
        st.rerun()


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
    st.dataframe([{"User": r["user_id"], "Questions": r["questions"],
                   "Last question": _fmt(r["last_question"])} for r in data["top_users"]],
                 use_container_width=True, hide_index=True)


def _audit_tab() -> None:
    st.dataframe([{"When": _fmt(r["ts"]), "Who": r["actor"], "Action": r["action"],
                   "User": r["target"] or "", "Detail": r["detail"] or ""}
                  for r in access.recent_audit()], use_container_width=True, hide_index=True)


def render(me: str, engine) -> None:
    st.title("Admin")
    pending = access.count_pending()
    t_users, t_model, t_usage, t_log = st.tabs(
        [f"Users ({pending} waiting)" if pending else "Users", "Model", "Usage", "Activity log"])
    with t_users:
        _users_tab(me)
    with t_model:
        _model_tab(me, engine)
    with t_usage:
        _usage_tab()
    with t_log:
        _audit_tab()
