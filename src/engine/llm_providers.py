"""
llm_providers.py: one interface over the local vLLM server and hosted APIs.

The engine calls stream_chat() or complete() with an `llm` dict and plain
{"role", "content"} messages and gets text back, so the UI never sees
provider-specific objects.

`llm` carries the resolved connection (set up on the admin page):
    type        local | mistral | openai | anthropic | openai_compat
    conn_id     id of the saved connection (used to cache clients)
    conn_rev    changes when the connection is edited (drops the cached client)
    base_url    endpoint ("" = the provider's default)
    api_key     the decrypted key, held in memory only
    model, temperature, max_tokens, effort, claude_fallbacks
                (effort "think" on a local model turns Qwen3 thinking on)

Connection types
----------------
local          vLLM on the GPU server (OpenAI-compatible). No data leaves the VM.
mistral        Mistral AI, EU-hosted (OpenAI-compatible endpoint).
openai         OpenAI.
anthropic      Anthropic Claude, through the official `anthropic` SDK.
openai_compat  Any other OpenAI-compatible endpoint (Azure, OVHcloud, another vLLM...).
"""

from __future__ import annotations

import os
import re
import time
from typing import Iterator

from openai import OpenAI, BadRequestError

IS_DOCKER = os.environ.get("RUNNING_IN_DOCKER", "false").lower() == "true"
VLLM_API_BASE = os.environ.get(
    "VLLM_API_BASE",
    "http://vllm-engine:8005/v1" if IS_DOCKER else "http://localhost:8005/v1",
)

TYPES = {
    "local": {
        "label": "Local model on the GPU server (vLLM)",
        "default_url": VLLM_API_BASE, "url_editable": False,
        "needs_key": False, "external": False, "suggested": [],
    },
    "mistral": {
        "label": "Mistral AI (EU-hosted)",
        "default_url": "https://api.mistral.ai/v1", "url_editable": False,
        "needs_key": True, "external": True,
        "suggested": ["mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"],
    },
    "openai": {
        "label": "OpenAI",
        "default_url": "https://api.openai.com/v1", "url_editable": False,
        "needs_key": True, "external": True, "suggested": [],
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "default_url": "https://api.anthropic.com", "url_editable": False,
        "needs_key": True, "external": True,
        "suggested": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    },
    "openai_compat": {
        "label": "Other OpenAI-compatible API",
        "default_url": "", "url_editable": True,
        "needs_key": False, "external": True, "suggested": [],
    },
}
# Environment variables still honoured as a fallback (imported once as connections).
ENV_KEYS = {"mistral": "MISTRAL_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

CLAUDE_EFFORTS = ["", "low", "medium", "high", "xhigh", "max"]  # "" = API default
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_clients: dict = {}


class ProviderNotConfigured(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Secrets never leave in error text
# --------------------------------------------------------------------------
_KEYLIKE = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|[A-Za-z0-9_\-]{32,})")


def scrub(text: str, secret: str | None = None) -> str:
    """Remove the key (and anything key-shaped) from provider error text."""
    text = str(text)
    if secret:
        text = text.replace(secret, "[key]")
    return _KEYLIKE.sub(lambda m: m.group(0)[:3] + "…[hidden]", text)


# --------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------
def _cache_key(llm: dict):
    return (llm.get("conn_id") or llm["type"], llm.get("conn_rev"))


def _remember(llm: dict, key, client) -> None:
    # Admin-page test probes are one-off: do not keep their clients (or keys).
    if not str(llm.get("conn_id", "")).startswith("probe-"):
        _clients[key] = client


def _openai_client(llm: dict) -> OpenAI:
    key = _cache_key(llm)
    if key in _clients:
        return _clients[key]
    t = llm["type"]
    base = llm.get("base_url") or TYPES[t]["default_url"] or None
    if t == "local":
        api_key = os.environ.get("VLLM_API_KEY", "") or "none"
    else:
        api_key = llm.get("api_key") or ""
        if TYPES[t]["needs_key"] and not api_key:
            raise ProviderNotConfigured("No API key is set for this connection")
        api_key = api_key or "none"
    if not base:
        raise ProviderNotConfigured("No endpoint URL is set for this connection")
    client = OpenAI(api_key=api_key, base_url=base, timeout=120, max_retries=1)
    _remember(llm, key, client)
    return client


def _anthropic_client(llm: dict):
    key = _cache_key(llm)
    if key in _clients:
        return _clients[key]
    if not llm.get("api_key"):
        raise ProviderNotConfigured("No API key is set for this connection")
    import anthropic  # imported lazily so the app runs without the package
    kw = {"api_key": llm["api_key"], "timeout": 300, "max_retries": 1}
    if llm.get("base_url"):
        kw["base_url"] = llm["base_url"]
    client = anthropic.Anthropic(**kw)
    _remember(llm, key, client)
    return client


def list_models(llm: dict) -> list[str]:
    """Model ids this connection's key can use. Raises on network/auth errors."""
    if llm["type"] == "anthropic":
        return [m.id for m in _anthropic_client(llm).models.list()]
    return sorted({m.id for m in _openai_client(llm).models.list()})


# --------------------------------------------------------------------------
# Message shaping
# --------------------------------------------------------------------------
def _split_system(messages: list[dict]) -> tuple[str, list[dict]]:
    """Anthropic takes the system prompt separately and needs strictly
    alternating user/assistant turns starting with a user turn."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns: list[dict] = []
    for m in messages:
        if m["role"] not in ("user", "assistant") or not (m.get("content") or "").strip():
            continue
        if turns and turns[-1]["role"] == m["role"]:
            turns[-1] = {"role": m["role"], "content": turns[-1]["content"] + "\n\n" + m["content"]}
        else:
            turns.append({"role": m["role"], "content": m["content"]})
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return system, turns


# --------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------
class TextStream:
    """Iterable of text chunks. After iteration, .meta holds what the provider
    reported: model, input_tokens, output_tokens, stop_reason, latency_ms."""

    def __init__(self, llm: dict, gen_factory):
        self.meta = {"provider": llm.get("conn_name") or llm["type"], "model": llm.get("model", ""),
                     "input_tokens": None, "output_tokens": None, "stop_reason": None, "latency_ms": None}
        self._factory = gen_factory

    def __iter__(self) -> Iterator[str]:
        t0 = time.time()
        try:
            yield from self._factory(self.meta)
        finally:
            self.meta["latency_ms"] = int((time.time() - t0) * 1000)


def stream_chat(llm: dict, messages: list[dict]) -> TextStream:
    if llm["type"] == "anthropic":
        return TextStream(llm, lambda meta: _anthropic_stream(llm, messages, meta))
    return TextStream(llm, lambda meta: _openai_stream(llm, messages, meta))


def _openai_kwargs(llm: dict, messages: list[dict], max_tokens: int, temperature, stream: bool) -> dict:
    t = llm["type"]
    kw = {"model": llm["model"], "messages": messages, "stream": stream}
    if t == "openai":
        # current OpenAI models take max_completion_tokens; max_tokens is legacy
        kw["max_completion_tokens"] = max_tokens
    else:
        kw["max_tokens"] = max_tokens
    if temperature is not None:
        kw["temperature"] = temperature
    if t == "local":
        # Qwen3: thinking only for streamed answers of a model the admin set to
        # "Think"; helper calls (query rewrite, titles) stay fast and plain.
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": bool(stream and thinks(llm))}}
    if stream and t in ("local", "openai"):
        kw["stream_options"] = {"include_usage": True}
    return kw


def _create_with_temperature_retry(client, kw):
    """Some OpenAI reasoning models only accept the default temperature.
    Retry once without it rather than failing the user's request."""
    try:
        return client.chat.completions.create(**kw)
    except BadRequestError as e:
        if "temperature" in kw and "temperature" in str(e).lower():
            kw = {k: v for k, v in kw.items() if k != "temperature"}
            return client.chat.completions.create(**kw)
        raise


THINK_EFFORT = "think"       # connection_models.effort value that turns thinking on (local models)
THINK_MIN_TOKENS = 6000      # thinking counts toward max_tokens; leave room for the answer


def thinks(llm: dict) -> bool:
    return llm.get("type") == "local" and llm.get("effort") == THINK_EFFORT


def strip_thinking(chunks: Iterator[str], meta: dict) -> Iterator[str]:
    """Drop a leading <think>...</think> block from a text stream, so users only
    see the answer. Text that does not start with <think> passes through as is."""
    buf, state = "", "start"
    for piece in chunks:
        if state == "answer":
            yield piece
            continue
        if state == "after":  # skip the blank lines between </think> and the answer
            piece = piece.lstrip()
            if piece:
                state = "answer"
                yield piece
            continue
        buf += piece
        if state == "start":
            head = buf.lstrip()
            if len(head) < len("<think>") and "<think>".startswith(head):
                continue  # not sure yet
            if not head.startswith("<think>"):
                state = "answer"
                yield buf
                buf = ""
                continue
            state = "thinking"
        if state == "thinking":
            end = buf.find("</think>")
            if end < 0:
                continue
            meta["thinking_chars"] = end
            rest = buf[end + len("</think>"):].lstrip()
            state, buf = ("answer", "") if rest else ("after", "")
            if rest:
                yield rest
    if state == "start" and buf:
        yield buf  # short reply that never became an answer or a think block
    # state "thinking" at the end = the answer ran out of tokens while thinking: nothing to show


def _openai_stream(llm: dict, messages: list[dict], meta: dict) -> Iterator[str]:
    if thinks(llm):
        yield from strip_thinking(_openai_stream_raw(llm, messages, meta), meta)
    else:
        yield from _openai_stream_raw(llm, messages, meta)


def _openai_stream_raw(llm: dict, messages: list[dict], meta: dict) -> Iterator[str]:
    client = _openai_client(llm)
    max_tokens = int(llm.get("max_tokens") or 4096)
    if thinks(llm):
        max_tokens = max(max_tokens, THINK_MIN_TOKENS)
    kw = _openai_kwargs(llm, messages, max_tokens, llm.get("temperature"), True)
    stream = _create_with_temperature_retry(client, kw)
    for chunk in stream:
        if chunk.choices:
            # vLLM started with a reasoning parser puts the thinking in
            # delta.reasoning_content; only the answer (content) is passed on.
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
            if chunk.choices[0].finish_reason:
                meta["stop_reason"] = chunk.choices[0].finish_reason
        usage = getattr(chunk, "usage", None)
        if usage:
            meta["input_tokens"] = getattr(usage, "prompt_tokens", None)
            meta["output_tokens"] = getattr(usage, "completion_tokens", None)
        if getattr(chunk, "model", None):
            meta["model"] = chunk.model


def _anthropic_kwargs(llm: dict, messages: list[dict], max_tokens: int) -> dict:
    system, turns = _split_system(messages)
    # Claude 5 models reject temperature/top_p, so none is sent. Depth is set
    # with output_config.effort; "" leaves the API default.
    kw = {"model": llm["model"], "max_tokens": max_tokens, "messages": turns}
    if system:
        kw["system"] = system
    if llm.get("effort"):
        kw["output_config"] = {"effort": llm["effort"]}
    return kw


def _anthropic_stream(llm: dict, messages: list[dict], meta: dict) -> Iterator[str]:
    client = _anthropic_client(llm)
    kw = _anthropic_kwargs(llm, messages, int(llm.get("max_tokens") or 4096))
    if llm.get("claude_fallbacks", True):
        # On a safety decline the API re-runs the request on a fallback
        # Claude model inside the same call.
        ctx = client.beta.messages.stream(**kw, betas=[CLAUDE_FALLBACK_BETA], fallbacks="default")
    else:
        ctx = client.messages.stream(**kw)
    with ctx as s:
        for text in s.text_stream:
            yield text
        final = s.get_final_message()
    meta["model"] = final.model
    meta["stop_reason"] = final.stop_reason
    meta["input_tokens"] = final.usage.input_tokens
    meta["output_tokens"] = final.usage.output_tokens
    if final.stop_reason == "refusal":
        yield "\n\n_The model declined to answer this request. Please rephrase it._"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_The answer was cut off at the length limit._"


# --------------------------------------------------------------------------
# One-shot completions (query rewrite, titles, model test)
# --------------------------------------------------------------------------
def complete(llm: dict, messages: list[dict], max_tokens: int, temperature: float | None = 0.0,
             meta: dict | None = None) -> str:
    if llm["type"] == "anthropic":
        # Claude 5 thinks before answering and thinking counts toward
        # max_tokens, so give short tasks room and keep effort low.
        kw = _anthropic_kwargs({**llm, "effort": "low"}, messages, max(max_tokens, 1024))
        resp = _anthropic_client(llm).messages.create(**kw)
        if meta is not None:
            meta.update(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    kw = _openai_kwargs(llm, messages, max_tokens, temperature, False)
    if llm["type"] == "openai":
        # reasoning models spend completion tokens on reasoning first
        kw["max_completion_tokens"] = max(max_tokens, 1024)
    resp = _create_with_temperature_retry(_openai_client(llm), kw)
    if meta is not None and getattr(resp, "usage", None):
        meta.update(input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens)
    return (resp.choices[0].message.content or "").strip()


def test_connection(llm: dict) -> tuple[bool, str, list[str]]:
    """Free check of endpoint and key: list the models the key can use."""
    _clients.pop(_cache_key(llm), None)
    try:
        models = list_models(llm)
        return True, f"Connected. {len(models)} models available to this key.", models
    except Exception as e:
        return False, _friendly(e, llm.get("api_key")), []


def test_model(llm: dict) -> tuple[bool, str]:
    """One short message to the model. Costs a few tokens."""
    t0 = time.time()
    meta: dict = {}
    try:
        out = complete(llm, [{"role": "user", "content": "Reply with the single word OK."}], 16, meta=meta)
        toks = (f", {meta.get('input_tokens')} in / {meta.get('output_tokens')} out tokens"
                if meta.get("input_tokens") is not None else "")
        return True, f"Replied {out[:40]!r} in {time.time() - t0:.1f} s{toks}"
    except Exception as e:
        return False, _friendly(e, llm.get("api_key"))


def _friendly(e: Exception, secret: str | None) -> str:
    status = getattr(e, "status_code", None)
    hint = {401: "The API key was rejected.", 403: "The key is not allowed to use this.",
            404: "Not found: check the endpoint URL or model name.",
            429: "Rate limit or no remaining credit on this account."}.get(status, "")
    if status in (401, 403):
        # Provider bodies for auth errors echo part of the key; leave them out.
        return f"{hint} (HTTP {status})"
    return scrub(f"{hint} {type(e).__name__}: {str(e)[:300]}".strip(), secret)
