"""
theme.py: GPT4Youth branding for the Streamlit app.

The logo, colours and fonts follow the project's own identity (gpt4youth.eu):
the robot "GPT 4 YOUTH" logo, navy #183972, robot blue #4899C3, green #86C100,
yellow #F2B705, Inter and Orbitron. The "Co-funded by the European Union"
emblem is the official file used on the project website.

Colours, radii and fonts live in .streamlit/config.toml; this module adds the
logo, avatars, the welcome screen, the EU acknowledgement and the few CSS
touches the theme options cannot express.

The images and the Orbitron font are kept in git as base64 text (brand/*.b64)
and decoded once into a temporary folder when the app starts.
"""

from __future__ import annotations

import base64
import html
import os
import re
import tempfile

import streamlit as st

import content_store as content

_PACKED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brand")
BRAND = os.path.join(tempfile.gettempdir(), "gpt4youth-brand")


def _unpack() -> None:
    """Decode brand/<name>.b64 to BRAND/<name>, rewriting only what changed."""
    os.makedirs(BRAND, exist_ok=True)
    for packed in os.listdir(_PACKED):
        if not packed.endswith(".b64"):
            continue
        with open(os.path.join(_PACKED, packed), "rb") as f:
            data = base64.b64decode(f.read())
        dest = os.path.join(BRAND, packed[:-4])
        if os.path.isfile(dest):
            with open(dest, "rb") as f:
                if f.read() == data:
                    continue
        tmp = f"{dest}.{os.getpid()}.part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)


_unpack()
LOGO = os.path.join(BRAND, "logo.png")             # official GPT 4 YOUTH logo
MARK = os.path.join(BRAND, "mark.png")             # the robot from the logo
FAVICON = os.path.join(BRAND, "favicon.png")
EU_EMBLEM = os.path.join(BRAND, "eu_cofunded.png")  # official "Co-funded by the EU"
ASSISTANT_AVATAR = os.path.join(BRAND, "avatar_assistant.png")
USER_AVATAR = os.path.join(BRAND, "avatar_user.png")
ORBITRON = os.path.join(BRAND, "Orbitron-latin.woff2")  # latin subset, weights 500 to 800

PROJECT_NO = "2024-1-ES02-KA220-YOU-000254878"
EU_DISCLAIMER = (
    "Funded by the European Union. Views and opinions expressed are however those of the "
    "author(s) only and do not necessarily reflect those of the European Union or the "
    "European Education and Culture Executive Agency (EACEA). Neither the European Union "
    "nor EACEA can be held responsible for them.")

# Icons for the starter questions, in order (the texts are editable in Admin > Site texts).
STARTER_ICONS = [":material/groups:", ":material/school:", ":material/flight:",
                 ":material/workspace_premium:"]

_CSS = """
<style>
/* Works in light and dark mode: brand colours are mixed with the text colour of
   the mode in use (currentColor), so nothing is tied to a white background.
   Logo and EU emblem sit on a white tile, as their artwork needs a light ground. */

/* Page width and rhythm */
.block-container { max-width: 980px; padding-top: 3.4rem; }
h1, h2, h3 { letter-spacing: -0.01em; }
h1 { color: color-mix(in srgb, #4899C3 22%, currentColor) !important; }

/* Sidebar: logo at the top, quiet conversation list, EU emblem at the foot */
[data-testid="stSidebarHeader"] { height: auto; padding-top: 1.1rem; padding-bottom: 0.6rem; }
img[data-testid="stSidebarLogo"] { height: 3.4rem; max-width: 12rem; background: #FFFFFF;
                                   border-radius: 0.7rem; padding: 0.25rem 0.5rem; box-sizing: content-box; }
.st-key-convlist button { justify-content: flex-start; text-align: left; }
.st-key-convlist button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.st-key-convlist [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 0.25rem; }
.st-key-convlist [data-testid="stColumn"] { min-width: 0; }
.st-key-convlist [data-testid="stColumn"]:last-child { flex: 0 0 2.4rem; }
.st-key-convlist [data-testid="stPopover"] button { padding: 0 0.2rem; border: none; background: transparent; }
.st-key-convlist [data-testid="stPopover"] button > div > div:last-child { display: none; }
/* Admin menu in the sidebar: grouped, left-aligned page buttons */
.st-key-admin_menu { gap: 0.15rem; }
.st-key-admin_menu [data-testid="stCaptionContainer"] { margin-top: 0.55rem; font-size: 0.74rem;
    text-transform: uppercase; letter-spacing: 0.05em; }
.st-key-admin_menu button { justify-content: flex-start; min-height: 2.1rem; padding: 0.2rem 0.7rem; }
.st-key-admin_menu button p { text-align: left; }
.st-key-sidebar_user p { font-size: 0.82rem; color: color-mix(in srgb, currentColor 72%, transparent);
                         overflow-wrap: anywhere; }
.g4y-eu { margin-top: 1.2rem; }
.g4y-eu img { width: 100%; max-width: 210px; display: block; background: #FFFFFF; border-radius: 0.5rem;
              padding: 0.35rem 0.45rem; box-sizing: border-box; }
.g4y-eu p { font-size: 0.68rem; line-height: 1.35; color: color-mix(in srgb, currentColor 62%, transparent);
            margin: 0.45rem 0 0; }

/* Chat messages */
[data-testid="stChatMessage"] { padding: 0.9rem 1.1rem; border-radius: 1rem; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
    background: color-mix(in srgb, #86C100 9%, transparent); }
[data-testid="stChatMessageAvatarCustom"] img, [data-testid="stChatMessage"] > img { border-radius: 0.6rem; }
[data-testid="stChatMessage"] hr { margin: 1rem 0; }

/* Chat input */
[data-testid="stChatInput"] > div { border-radius: 1.2rem; box-shadow: 0 6px 24px rgba(24,57,114,0.10); }

/* Welcome screen */
.g4y-hero { text-align: center; margin: 0.4rem auto 1.2rem; }
.g4y-robot { width: 112px; height: 112px; margin: 0 auto 0.7rem; border-radius: 50%;
             display: flex; align-items: center; justify-content: center; position: relative;
             background: radial-gradient(circle at 50% 45%, #FFFFFF 0%, #E6F2FA 62%, #D3E8F5 100%);
             box-shadow: 0 10px 30px rgba(72,153,195,0.25); }
.g4y-robot img { width: 74px; }
.g4y-robot i { position: absolute; border-radius: 50%; }
.g4y-robot i.a { width: 16px; height: 16px; background: #F2B705; top: 6px; right: 8px; }
.g4y-robot i.b { width: 11px; height: 11px; background: #86C100; bottom: 10px; left: 6px; }
.g4y-robot i.c { width: 8px; height: 8px; background: #2EDAF1; top: 22px; left: -2px; }
.g4y-hero h1 { font-family: "Orbitron", "Inter", sans-serif; font-size: 1.8rem; font-weight: 700;
               color: color-mix(in srgb, #4899C3 22%, currentColor) !important;
               margin: 0.6rem 0 0.3rem; letter-spacing: 0; }
.g4y-hero h1 .y { color: color-mix(in srgb, #86C100 72%, currentColor); }
.g4y-hero p.lead { color: color-mix(in srgb, currentColor 80%, transparent); font-size: 1.05rem;
                   max-width: 620px; margin: 0 auto; }
.g4y-pill { display: inline-block; font-size: 0.78rem; font-weight: 600;
            color: color-mix(in srgb, #86C100 55%, currentColor);
            background: color-mix(in srgb, #86C100 15%, transparent);
            border-radius: 999px; padding: 0.22rem 0.75rem; }
.st-key-starters button { min-height: 3.6rem; justify-content: flex-start; text-align: left;
                          box-shadow: 0 2px 10px rgba(24,57,114,0.06); }
.st-key-starters button:hover { border-color: #4899C3; color: inherit;
                                background: color-mix(in srgb, #4899C3 9%, transparent); }
.st-key-starters button [data-testid="stIconMaterial"] { color: #4899C3; }
.g4y-note { text-align: center; color: color-mix(in srgb, currentColor 62%, transparent);
            font-size: 0.8rem; margin-top: 0.6rem; }
.g4y-funded { display: flex; align-items: center; gap: 1rem; justify-content: center;
              margin: 1.4rem auto 0; max-width: 760px; padding-top: 1rem;
              border-top: 1px solid color-mix(in srgb, currentColor 13%, transparent); }
.g4y-funded img { height: 38px; background: #FFFFFF; border-radius: 0.4rem; padding: 0.25rem 0.35rem; }
.g4y-funded p { font-size: 0.72rem; color: color-mix(in srgb, currentColor 62%, transparent);
                margin: 0; line-height: 1.4; }
@media (max-width: 640px) {
  .g4y-funded { flex-direction: column; text-align: center; }
  .g4y-hero h1 { font-size: 1.5rem; }
}

/* Waiting-for-approval card */
.g4y-card { max-width: 560px; margin: 3rem auto; padding: 2rem 2.2rem;
            border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
            border-radius: 1.2rem; text-align: center; box-shadow: 0 8px 30px rgba(24,57,114,0.07); }
.g4y-card img { width: 180px; background: #FFFFFF; border-radius: 0.8rem; padding: 0.4rem 0.7rem; }
.g4y-card h2 { margin: 1rem 0 0.4rem; color: color-mix(in srgb, #4899C3 22%, currentColor); }
.g4y-card p { color: color-mix(in srgb, currentColor 80%, transparent); }
</style>
"""


def _data_uri(path: str) -> str:
    mime = {".svg": "image/svg+xml", ".woff2": "font/woff2"}.get(os.path.splitext(path)[1], "image/png")
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


# Orbitron for the welcome heading, embedded so users' browsers never call Google.
_FONT_CSS = ("<style>@font-face { font-family: 'Orbitron'; font-style: normal; font-weight: 500 800; "
             f"font-display: swap; src: url({_data_uri(ORBITRON)}) format('woff2'); }}</style>")


def apply() -> None:
    """Logo in the sidebar and the CSS touches. Call once per run, early."""
    st.logo(LOGO, icon_image=MARK, size="large")
    st.markdown(_FONT_CSS + _CSS, unsafe_allow_html=True)


def _greeting_html(text: str) -> str:
    """Escape the greeting; *word* becomes the green highlight."""
    return re.sub(r"\*([^*]+)\*", r'<span class="y">\1</span>', html.escape(text))


def welcome(first_name: str | None = None, texts: dict | None = None) -> str | None:
    """Welcome screen for an empty conversation. Returns a starter question
    if one was clicked."""
    t = texts or content.site_texts()
    hello = f"Hello {html.escape(first_name)}," if first_name else "Hello,"
    pill = f'<span class="g4y-pill">{html.escape(t["pill"])}</span>' if t["pill"] else ""
    lead = f'<p class="lead">{html.escape(t["lead"])}</p>' if t["lead"] else ""
    st.markdown(
        f"""<div class="g4y-hero">
          <div class="g4y-robot"><i class="a"></i><i class="b"></i><i class="c"></i>
            <img src="{_data_uri(MARK)}" alt=""></div>
          {pill}
          <h1>{hello} {_greeting_html(t["greeting"])}</h1>
          {lead}
        </div>""",
        unsafe_allow_html=True,
    )
    picked = None
    with st.container(key="starters"):
        cols = st.columns(2)
        for i, s in enumerate(t["starters"]):
            if cols[i % 2].button(f"**{s['label']}**  \n{s['question']}",
                                  icon=STARTER_ICONS[i % len(STARTER_ICONS)], key=f"starter_{i}",
                                  width="stretch"):
                picked = s["question"]
    funded_banner()
    return picked


def notice(texts: dict | None = None) -> None:
    """The admins' notice banner, if one is switched on."""
    n = (texts or content.site_texts())["notice"]
    if n.get("active") and n.get("text"):
        show = {"warning": st.warning, "success": st.success}.get(n.get("level"), st.info)
        show(n["text"], icon={"warning": ":material/warning:", "success": ":material/check_circle:"}
             .get(n.get("level"), ":material/campaign:"))


def funded_banner() -> None:
    """EU acknowledgement with the official emblem (Erasmus+ visibility rules)."""
    st.markdown(
        f"""<div class="g4y-funded"><img src="{_data_uri(EU_EMBLEM)}"
        alt="Co-funded by the European Union"><p>GPT4YOUTH, project no. {PROJECT_NO}.
        {EU_DISCLAIMER}</p></div>""",
        unsafe_allow_html=True,
    )


def sidebar_emblem() -> None:
    st.markdown(
        f"""<div class="g4y-eu"><img src="{_data_uri(EU_EMBLEM)}"
        alt="Co-funded by the European Union"><p>GPT4YOUTH · {PROJECT_NO}</p></div>""",
        unsafe_allow_html=True,
    )


def footnote(texts: dict | None = None) -> None:
    text = (texts or content.site_texts())["footnote"]
    if text:
        st.markdown(f'<div class="g4y-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def access_card(title: str, body: str) -> None:
    st.markdown(
        f"""<div class="g4y-card"><img src="{_data_uri(LOGO)}" alt="GPT4Youth">
        <h2>{title}</h2><p>{body}</p></div>""",
        unsafe_allow_html=True,
    )
    funded_banner()


def first_name(user_id: str) -> str | None:
    """A friendly first name from the login email, if it looks like one."""
    local = (user_id or "").split("@")[0]
    part = local.replace("_", ".").replace("-", ".").split(".")[0]
    return part.capitalize() if part.isalpha() and 2 <= len(part) <= 12 else None
