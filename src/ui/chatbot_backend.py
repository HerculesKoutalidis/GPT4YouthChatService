import html
import os
import urllib.parse
import streamlit as st
from PIL import Image
from src.engine.rag_engine import ChatEngine
from src.engine.rag_engine import config

# chat_store.py lives next to this file (src/ui/). Streamlit puts the main
# script's directory on sys.path, so a plain import works. If your setup runs
# everything as the `src` package, change this to: from src.ui import chat_store as store
import chat_store as store
import access_store as access
import connection_store as cs
import profile_store as ps
import admin_pages
import library_store
import content_store as content
import quality_store
import retention
import theme

# --- Page Config (MUST BE FIRST) ---
# Texts users see (welcome, starters, notice...) come from Admin > Site texts.
texts = content.site_texts()
st.set_page_config(page_title=texts["page_title"], page_icon=theme.FAVICON, layout="wide",
                   initial_sidebar_state="auto")
theme.apply()

# --- Configuration & Assets ---
USER_AVATAR = theme.USER_AVATAR
ASSISTANT_AVATAR = theme.ASSISTANT_AVATAR

TITLE_DISPLAY_LEN = 28  # sidebar shows first ~20 chars + "…"


# --- Initialize Engine (once) ---
@st.cache_resource
def load_engine():
    return ChatEngine()


# --- Initialize DB (once) ---
@st.cache_resource
def init_store():
    store.init_db()
    access.init_access()
    cs.init_connections(config["llm"]["model_name"])
    ps.init_profiles(engine.default_profile)
    library_store.init_library()
    library_store.start_worker()  # one indexing job at a time, in the background
    content.init_content()
    quality_store.init_quality()
    retention.start_worker()  # daily clean-up, only if GPT4YOUTH_RETENTION=on
    return True


engine = load_engine()
init_store()


# --- Identity -----------------------------------------------------------------
# oauth2-proxy (v7.7.1) STRIPS any client-sent X-Forwarded-Email / X-Forwarded-User
# from the incoming request and then sets them from the validated Keycloak token,
# so only those two headers can be trusted. X-Auth-Request-* headers are NOT
# stripped on the way upstream (set_xauthrequest only adds them to responses),
# so a logged-in user could forge them: never read them here.
TRUSTED_IDENTITY_HEADERS = ("X-Forwarded-Email", "X-Forwarded-User")


def get_current_user() -> str:
    try:
        headers = getattr(st.context, "headers", None)
        if headers:
            for h in TRUSTED_IDENTITY_HEADERS:
                val = (headers.get(h) or "").strip()
                if val:
                    return val
    except Exception:
        pass
    # Local development without oauth2-proxy only. Leave unset in production.
    dev_user = os.environ.get("GPT4YOUTH_DEV_USER", "").strip()
    if dev_user:
        return dev_user
    # No trusted identity: refuse rather than fall back to a shared account.
    st.error("We could not confirm who you are. Please reload the page or log in again.")
    st.stop()


# --- Title helpers ------------------------------------------------------------
def make_title(first_user_message: str) -> str:
    """LLM-generated conversation title if the engine supports it; else the raw
    first message. Both get truncated for display by _short()."""
    text = (first_user_message or "").strip()
    try:
        if hasattr(engine, "generate_title"):
            llm_title = engine.generate_title(text, admin_pages.current_llm(engine),
                                              ps.live(engine.default_profile))
            if llm_title and llm_title.strip():
                return llm_title.strip()
    except Exception:
        pass
    return text or "New chat"


def _short(title: str, n: int = TITLE_DISPLAY_LEN) -> str:
    title = (title or "Untitled").strip()
    return title if len(title) <= n else title[:n].rstrip() + "…"


# --- Session helpers ----------------------------------------------------------
def _fresh_messages():
    return [{"role": "system", "content": config["system_instructions"]}]


def start_new_chat():
    """Reset to an empty, unsaved conversation."""
    st.session_state.messages = _fresh_messages()
    st.session_state.conversation_id = None
    st.session_state.editing_last = False
    st.session_state.needs_title = False


def load_chat(conv_id: str):
    """Load a past conversation into the main view. System prompt is re-prepended
    from CURRENT config, so prompt fixes apply retroactively."""
    st.session_state.messages = _fresh_messages() + store.get_messages(conv_id, user_id)
    st.session_state.conversation_id = conv_id
    st.session_state.editing_last = False
    st.session_state.needs_title = False


# --- Core UI Logic ------------------------------------------------------------
def process_query(prompt) -> bool:
    """Stream the engine's reply, append deterministic citations, persist it.
    Returns True when an answer was given."""
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        message_placeholder = st.empty()
        full_response = ""
        stream = None
        try:
            # sources belong to THIS request; the engine object is shared by all users.
            # The model is whatever an admin chose on the Model page (default: local vLLM).
            llm = admin_pages.current_llm(engine)
            # Instructions and search settings: the version an admin published.
            profile = ps.live(engine.default_profile)
            stream, sources = engine.get_llm_response_with_sources(
                st.session_state.messages, prompt, llm, profile)
            for text in stream:
                full_response += text
                message_placeholder.markdown(full_response + "")
            access.log_usage(user_id, st.session_state.conversation_id, stream.meta, ok=True)

            # append deterministic citations (guaranteed, not model-dependent)
            sources_md = engine.format_sources(sources)
            if sources_md:
                full_response += "\n" + sources_md

            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})

            # persist the assistant turn (conversation was created on the user turn)
            if st.session_state.conversation_id:
                store.append_message(st.session_state.conversation_id, "assistant", full_response, user_id)
            return True
        except Exception as e:
            if stream is not None:
                access.log_usage(user_id, st.session_state.conversation_id, stream.meta, ok=False)
            print(f"Engine error: {type(e).__name__}: {e}")
            st.error("Sorry, the assistant could not answer just now. Please try again in a moment.")
            return False


# --- Ratings on answers ---------------------------------------------------------
SHARED_NOTE = ("Your rating, with this question and answer, is shared with the GPT4Youth team "
               "to improve the assistant.")


def _on_rate(conv_id: str, seq: int, key: str) -> None:
    value = st.session_state.get(key)
    content.rate(conv_id, seq, user_id, value)
    if value is not None:
        st.toast("Thanks for the rating. " + SHARED_NOTE, icon=":material/thumb_up:")


def rating_widget(conv_id: str, seq: int, saved: dict | None) -> None:
    """Thumbs up or down under an answer, plus an optional comment."""
    key = f"fb_{conv_id}_{seq}"
    c1, c2 = st.columns([1, 5], vertical_alignment="center")
    with c1:
        st.feedback("thumbs", key=key, default=saved["rating"] if saved else None,
                    on_change=_on_rate, args=(conv_id, seq, key))
    rating = st.session_state.get(key, saved["rating"] if saved else None)
    if rating is None:
        return
    has_comment = bool(saved and saved.get("comment"))
    with c2.popover("Edit comment" if has_comment else "Add a comment", type="tertiary",
                    icon=":material/chat_bubble:"):
        with st.form(f"fbc_{key}", border=False):
            text = st.text_area("What was good?" if rating == 1 else "What could be better?",
                                value=saved["comment"] if saved else "", max_chars=1000)
            st.caption(SHARED_NOTE)
            if st.form_submit_button("Send"):
                content.rate(conv_id, seq, user_id, rating, comment=text)
                st.toast("Thanks, your comment was sent.", icon=":material/check:")
                st.rerun()


# --- Session State (init) -----------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = _fresh_messages()
if "editing_last" not in st.session_state:
    st.session_state.editing_last = False
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "needs_title" not in st.session_state:
    st.session_state.needs_title = False
if "dev_user_field" not in st.session_state:
    st.session_state.dev_user_field = "dev_user"

@st.dialog("Help", width="large")
def help_dialog() -> None:
    st.markdown(content.page_markdown("help", texts))


@st.dialog("Privacy notice", width="large")
def privacy_dialog() -> None:
    try:
        llm = admin_pages.current_llm(engine)
    except Exception:  # the page must open even if the model settings cannot be read
        llm = {}
    st.markdown(content.page_markdown("privacy", texts, llm))


def info_links(key: str = "info") -> None:
    """Help and privacy notice, in the sidebar of every screen."""
    with st.container(key=f"sidebar_links_{key}"):
        c1, c2 = st.columns(2, gap="small")
        if c1.button("Help", icon=":material/help:", type="tertiary", key=f"help_{key}",
                     width="stretch"):
            help_dialog()
        if c2.button("Privacy", icon=":material/privacy_tip:", type="tertiary", key=f"privacy_{key}",
                     width="stretch"):
            privacy_dialog()


def logout_button(key: str = "logout") -> None:
    if st.button("Log out", icon=":material/logout:", width="stretch", key=key):
        # 1. Clear oauth2-proxy session, then
        # 2. Redirect to Keycloak logout so the IdP session is also terminated.
        #    post_logout_redirect_uri brings the user back to the app (→ fresh login).
        #    Keycloak's pages for this realm are served on our own address
        #    (realm Frontend URL), so the logout path is relative to the site.
        _KC_LOGOUT = (
            "/realms/GPT4YOUTH/protocol/openid-connect/logout"
            "?client_id=chatbot_service"
            "&post_logout_redirect_uri=https%3A%2F%2Fgpt4youth.gpu.epu.ntua.gr%2F"
        )
        # oauth2-proxy's /oauth2/sign_out accepts ?rd= to redirect after clearing its
        # cookie; rd is encoded so its own "&" does not end the parameter.
        _LOGOUT_URL = "/oauth2/sign_out?rd=" + urllib.parse.quote(_KC_LOGOUT, safe="")
        st.markdown(
            f'<meta http-equiv="refresh" content="0;url={_LOGOUT_URL}">',
            unsafe_allow_html=True,
        )


user_id = get_current_user()

# --- Access gate --------------------------------------------------------------
# Sign-up is open in Keycloak; using the assistant needs an admin's approval.
me = access.ensure_user(user_id)
if me["status"] != "approved":
    if me["status"] == "pending":
        theme.access_card(
            "Your account is waiting for approval",
            f"Thanks for signing up. An administrator needs to approve <b>{html.escape(user_id)}</b> "
            "before you can use the assistant. Keep this page open and it will continue by itself, "
            "or come back later.")

        @st.fragment(run_every=15)
        def watch_approval():
            # Draws nothing: looks up the status and reloads the app once it changes.
            if access.ensure_user(user_id)["status"] != "pending":
                st.rerun()

        watch_approval()
    else:
        theme.access_card(
            "Access removed",
            "Your access to the assistant has been removed. Contact the GPT4Youth team "
            "if you think this is a mistake.")
    with st.sidebar:
        st.caption(f"Logged in as: **{user_id}**")
        info_links("s1")
        logout_button()
        theme.sidebar_emblem()
    st.stop()

is_admin = me["role"] in ("admin", "editor")  # editors see the Assistant and Library tabs

# --- SIDEBAR: conversations ---------------------------------------------------
def _view_changed() -> None:
    # A segmented control can be switched off by clicking the chosen option again;
    # keep the last choice instead, and keep the web address in step.
    if st.session_state.get("view") is None:
        st.session_state["view"] = st.session_state.get("_view_last", "Chat")
    st.session_state["_view_last"] = st.session_state["view"]
    if st.session_state["view"] == "Admin":
        st.query_params["admin"] = st.session_state.get("admin_page") or "users"
    elif "admin" in st.query_params:
        del st.query_params["admin"]


with st.sidebar:
    view = "Chat"
    if is_admin:
        _pending = access.count_pending() if me["role"] == "admin" else 0
        if "view" not in st.session_state:  # a reload or bookmark of an admin page opens it
            st.session_state["view"] = st.session_state["_view_last"] = (
                "Admin" if "admin" in st.query_params else "Chat")
        view = st.segmented_control(
            # Fixed labels: a count in the label changes the widget's identity, so each
            # approval would reset it to its default and leave the Admin page.
            "View", ["Chat", "Admin"], key="view", on_change=_view_changed,
        ) or "Chat"
        if _pending and view != "Admin":
            st.caption(f"{_pending} waiting for approval")
        if view == "Admin":
            admin_page = admin_pages.sidebar_menu(me["role"], _pending)
        st.divider()

if view == "Admin":
    with st.sidebar:
        with st.container(key="sidebar_user"):
            st.caption(f"Signed in as {user_id} ({me['role']})")
        info_links("s2")
        logout_button()
        theme.sidebar_emblem()
    admin_pages.render(user_id, engine, me["role"], admin_page)
    st.stop()

with st.sidebar:
    if st.button("New chat", icon=":material/edit_square:", width="stretch", type="primary"):
        start_new_chat()
        st.rerun()

    st.markdown("**Recent conversations**")

    conversations = store.list_conversations(user_id)
    if not conversations:
        st.caption("Your conversations will appear here.")

    convlist = st.container(key="convlist")
    for conv in conversations:
        cid = conv["id"]
        is_active = cid == st.session_state.conversation_id
        full_title = conv["title"] or "Untitled"

        col_open, col_menu = convlist.columns([5, 1], vertical_alignment="center", gap="small")

        # Open / load this conversation. Full title on hover; truncated label.
        if col_open.button(
            _short(full_title),
            key=f"open_{cid}",
            width="stretch",
            help=full_title,
            type="secondary" if is_active else "tertiary",
        ):
            load_chat(cid)
            st.rerun()

        # "⋮" menu: Rename / Delete (extensible later).
        with col_menu.popover("", icon=":material/more_vert:", width="stretch"):
            new_name = st.text_input(
                "Rename chat",
                value=full_title,
                key=f"rename_input_{cid}",
                max_chars=80,
            )
            c1, c2 = st.columns(2)
            if c1.button("Save", icon=":material/check:", key=f"rename_btn_{cid}", width="stretch"):
                store.rename_conversation(cid, new_name, user_id)
                st.rerun()
            if c2.button("Delete", icon=":material/delete:", key=f"del_{cid}", width="stretch"):
                store.delete_conversation(cid, user_id)
                if is_active:
                    start_new_chat()
                st.rerun()

    # --- User info & Logout ---
    st.divider()
    with st.container(key="sidebar_user"):
        st.caption(f"Signed in as {user_id}")
    info_links("s3")
    logout_button()
    theme.sidebar_emblem()


def submit_prompt(prompt: str) -> None:
    """Store a new user message and rerun so it is answered."""
    st.session_state.editing_last = False
    # Create the conversation lazily on the FIRST user message (empty chats
    # never hit the DB). Provisional title = first message; upgraded to an
    # LLM title after the first answer (see needs_title below).
    if st.session_state.conversation_id is None:
        st.session_state.conversation_id = store.create_conversation(user_id, title=prompt)
        st.session_state.needs_title = True
    store.append_message(st.session_state.conversation_id, "user", prompt, user_id)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()


# --- Notice banner (Admin > Site texts) ------------------------------------------
theme.notice(texts)

# --- Welcome screen (empty conversation) --------------------------------------
if not any(m["role"] != "system" for m in st.session_state.messages):
    starter = theme.welcome(theme.first_name(user_id), texts)
    if starter:
        submit_prompt(starter)


# --- UI Layout: Chat History --------------------------------------------------
# 1. Identify the last user message index
last_user_idx = None
for i in range(len(st.session_state.messages) - 1, -1, -1):
    if st.session_state.messages[i]["role"] == "user":
        last_user_idx = i
        break

# 2. Display chat history
conv_id = st.session_state.conversation_id
ratings = content.ratings_for(conv_id, user_id) if conv_id else {}
for i, message in enumerate(st.session_state.messages):
    if message["role"] == "system":
        continue

    avatar_path = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR

    with st.chat_message(message["role"], avatar=avatar_path):
        if i == last_user_idx and st.session_state.editing_last:
            with st.form(key="edit_last_prompt_form"):
                edited_text = st.text_area("Edit your prompt:", value=message["content"])
                col1, col2 = st.columns([1, 5])
                if col1.form_submit_button("Update"):
                    st.session_state.messages[i]["content"] = edited_text
                    st.session_state.messages = st.session_state.messages[: i + 1]
                    # sync DB: this user message is at seq (i - 1) because the
                    # system prompt at session index 0 is NOT stored. Remove it
                    # and everything after, then re-add the edited text; the
                    # regenerated assistant turn is persisted by process_query.
                    if st.session_state.conversation_id:
                        store.truncate_from(st.session_state.conversation_id, i - 1, user_id)
                        content.clear_from(st.session_state.conversation_id, i - 1, user_id)
                        store.append_message(
                            st.session_state.conversation_id, "user", edited_text, user_id
                        )
                    st.session_state.editing_last = False
                    st.rerun()
                if col2.form_submit_button("Cancel"):
                    st.session_state.editing_last = False
                    st.rerun()
        else:
            st.markdown(message["content"])
            if i == last_user_idx and not st.session_state.editing_last:
                if st.button("Edit", icon=":material/edit:", type="tertiary", key=f"btn_edit_{i}"):
                    st.session_state.editing_last = True
                    st.rerun()
            # Stored answers can be rated (seq = i - 1: the system prompt is not stored).
            if message["role"] == "assistant" and conv_id:
                rating_widget(conv_id, i - 1, ratings.get(i - 1))

# --- Trigger Processing of last user's message --------------------------------
if (
    len(st.session_state.messages) > 0
    and st.session_state.messages[-1]["role"] == "user"
    and not st.session_state.editing_last
):
    answered = process_query(st.session_state.messages[-1]["content"])

    # Auto-title a brand-new conversation from its first user message, AFTER the
    # first answer (so the title call never delays the reply). Falls back to the
    # truncated first message if the engine has no generate_title().
    if st.session_state.needs_title and st.session_state.conversation_id:
        first_user = next(
            (m["content"] for m in st.session_state.messages if m["role"] == "user"), ""
        )
        store.rename_conversation(st.session_state.conversation_id, make_title(first_user), user_id)
        st.session_state.needs_title = False
        st.rerun()
    # Redraw once so the new answer gets its rating buttons. Never after a
    # failure: the question would be asked again in a loop.
    if answered and st.session_state.conversation_id:
        st.rerun()

# --- User Input Field ---------------------------------------------------------
if prompt := st.chat_input(texts["input_placeholder"] or None):
    submit_prompt(prompt)
with st.container():
    theme.footnote(texts)
