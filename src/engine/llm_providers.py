"""
llm_providers.py: one interface over the local vLLM server and hosted APIs.

The admin page picks a provider and a model; the engine calls stream_chat()
or complete() with plain {"role", "content"} messages and gets text back, so
the UI never sees provider-specific objects.

Providers
---------
local      vLLM on the GPU server (OpenAI-compatible). No data leaves the VM.
mistral    Mistral AI, EU-hosted (OpenAI-compatible endpoint).
openai     OpenAI.
anthropic  Anthropic Claude, through the official `anthropic` SDK.

API keys are read from the server environment (.env) only. They are never
stored in the database or shown in the UI.
"""

from __future__ import annotations

import os
import time
from typing import Iterator

from openai import OpenAI, BadRequestError

IS_DOCKER = os.environ.get("RUNNING_IN_DOCKER", "false").lower() == "true"
VLLM_API_BASE = os.environ.get(
    "VLLM_API_BASE",
    "http://vllm-engine:8005/v1" if IS_DOCKER else "http://localhost:8005/v1",
)

PROVIDERS = {
    "local": {
        "label": "Local model on the GPU server (vLLM)",
        "env_key": None,
        "external": False,
        "suggested": [],  # filled from config / the server's model list
    },
    "mistral": {
        "label": "Mistral AI (EU-hosted API)",
        "env_key": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "external": True,
        "suggested": ["mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"],
    },
    "openai": {
        "label": "OpenAI API",
        "env_key": "OPENAI_API_KEY",
        "base_url": None,
        "external": True,
        "suggested": [],
    },
    "anthropic": {
        "label": "Anthropic Claude API",
        "env_key": "ANTHROPIC_API_KEY",
        "external": True,
        "suggested": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    },
}

CLAUDE_EFFORTS = ["", "low", "medium", "high", "xhigh", "max"]  # "" = API default
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_clients: dict = {}


class ProviderNotConfigured(RuntimeError):
    pass


def is_configured(provider: str) -> bool:
    env_key = PROVIDERS[provider]["env_key"]
    return env_key is None or bool(os.environ.get(env_key, "").strip())


def _openai_client(provider: str) -> OpenAI:
    if provider in _clients:
        return _clients[provider]
    if provider == "local":
        client = OpenAI(api_key=os.environ.get("VLLM_API_KEY", "") or "none", base_url=VLLM_API_BASE)
    else:
        spec = PROVIDERS[provider]
        key = os.environ.get(spec["env_key"], "").strip()
        if not key:
            raise ProviderNotConfigured(f"{spec['env_key']} is not set on the server")
        client = OpenAI(api_key=key, base_url=spec["base_url"]) if spec["base_url"] else OpenAI(api_key=key)
    _clients[provider] = client
    return client


def _anthropic_client():
    if "anthropic" in _clients:
        return _clients["anthropic"]
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise ProviderNotConfigured("ANTHROPIC_API_KEY is not set on the server")
    import anthropic  # imported lazily so the app runs without the package
    client = anthropic.Anthropic(api_key=key)
    _clients["anthropic"] = client
    return client


def list_models(provider: str) -> list[str]:
    """Model ids the provider offers to this key, newest first where the API
    orders them. Raises on network/auth errors so the admin page can show it."""
    if provider == "anthropic":
        return [m.id for m in _anthropic_client().models.list()]
    ids = [m.id for m in _openai_client(provider).models.list()]
    return sorted(set(ids))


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

    def __init__(self, provider: str, model: str, gen_factory):
        self.meta = {"provider": provider, "model": model, "input_tokens": None,
                     "output_tokens": None, "stop_reason": None, "latency_ms": None}
        self._factory = gen_factory

    def __iter__(self) -> Iterator[str]:
        t0 = time.time()
        try:
            yield from self._factory(self.meta)
        finally:
            self.meta["latency_ms"] = int((time.time() - t0) * 1000)


def stream_chat(llm: dict, messages: list[dict]) -> TextStream:
    provider = llm.get("provider", "local")
    model = llm.get("model", "")
    if provider == "anthropic":
        return TextStream(provider, model, lambda meta: _anthropic_stream(llm, messages, meta))
    return TextStream(provider, model, lambda meta: _openai_stream(llm, messages, meta))


def _openai_kwargs(llm: dict, messages: list[dict], max_tokens: int, temperature, stream: bool) -> dict:
    provider = llm.get("provider", "local")
    kw = {"model": llm["model"], "messages": messages, "stream": stream}
    if provider == "openai":
        # current OpenAI models take max_completion_tokens; max_tokens is legacy
        kw["max_completion_tokens"] = max_tokens
    else:
        kw["max_tokens"] = max_tokens
    if temperature is not None:
        kw["temperature"] = temperature
    if provider == "local":
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}  # Qwen3
    if stream and provider in ("local", "openai"):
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


def _openai_stream(llm: dict, messages: list[dict], meta: dict) -> Iterator[str]:
    client = _openai_client(llm.get("provider", "local"))
    kw = _openai_kwargs(llm, messages, int(llm.get("max_tokens", 4096)), llm.get("temperature"), True)
    stream = _create_with_temperature_retry(client, kw)
    for chunk in stream:
        if chunk.choices:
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
    client = _anthropic_client()
    kw = _anthropic_kwargs(llm, messages, int(llm.get("max_tokens", 4096)))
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
# One-shot completions (query rewrite, titles, connection test)
# --------------------------------------------------------------------------
def complete(llm: dict, messages: list[dict], max_tokens: int, temperature: float | None = 0.0) -> str:
    provider = llm.get("provider", "local")
    if provider == "anthropic":
        # Claude 5 thinks before answering and thinking counts toward
        # max_tokens, so give short tasks room and keep effort low.
        kw = _anthropic_kwargs({**llm, "effort": "low"}, messages, max(max_tokens, 1024))
        resp = _anthropic_client().messages.create(**kw)
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    client = _openai_client(provider)
    kw = _openai_kwargs(llm, messages, max_tokens, temperature, False)
    if provider == "openai":
        # reasoning models spend completion tokens on reasoning first
        kw["max_completion_tokens"] = max(max_tokens, 1024)
    resp = _create_with_temperature_retry(client, kw)
    return (resp.choices[0].message.content or "").strip()


def test_connection(llm: dict) -> tuple[bool, str]:
    """Tiny request to check the key and model. Costs a few tokens."""
    t0 = time.time()
    try:
        out = complete(llm, [{"role": "user", "content": "Reply with the single word OK."}], 16)
        return True, f"Replied {out[:40]!r} in {time.time() - t0:.1f} s"
    except Exception as e:  # shown to admins only
        return False, f"{type(e).__name__}: {str(e)[:300]}"
