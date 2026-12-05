import os, yaml
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector

from .tei_client import embed as tei_embed, rerank as tei_rerank
from . import llm_providers
from .citation_guard import GuardedStream
from .llm_providers import VLLM_API_BASE  # noqa: F401  (kept for older imports)


# --------------------------------------------------
# Environment-aware service endpoints
# --------------------------------------------------
IS_DOCKER = os.environ.get("RUNNING_IN_DOCKER", "false").lower() == "true"

QDRANT_URL = (
    "http://qdrant-gptforyouth:6333"
    if IS_DOCKER
    else "http://localhost:6343"
)

# Named-vector labels on the child collection (must match ingest_pdfs.py).
DENSE_NAME = "dense"
SPARSE_NAME = "sparse"
SPARSE_MODEL_ID = "Qdrant/bm25"

# --------------------------------------------------
# Configuration loader
# --------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config():
    """Load config.yaml, optionally overridden by config.local.yaml."""
    base_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    local_path = os.path.join(os.path.dirname(__file__), "..", "config.local.yaml")

    with open(base_path, "r") as f:
        config = yaml.safe_load(f)

    if os.path.exists(local_path):
        with open(local_path, "r") as f:
            local_config = yaml.safe_load(f)
            _deep_merge(config, local_config)
    return config

config = load_config()


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _format_pages(ps, pe):
    if ps and pe:
        return f"p.{ps}" if ps == pe else f"pp.{ps}-{pe}"
    if ps:
        return f"p.{ps}"
    return ""


# --------------------------------------------------
# Assistant profile: everything an admin can tune from the Admin page.
# These are the factory defaults; published versions live in the database
# (src/ui/profile_store.py) and are passed in per request as `profile`.
# --------------------------------------------------
DEFAULT_ANSWER_GUIDANCE = (
    "Use the retrieved material below to give concrete, youth-work-specific help. "
    "The material comes from real youth-work manuals and EU programme guides; draw "
    "specific methods, activities, structures, rules, and procedures from it rather "
    "than giving generic advice. When you describe an activity from the material, "
    "include ALL its steps, timing, materials, and facilitator notes so the youth "
    "worker can run it directly — do not just name it and say 'see manual X'. "
    "When a method or fact comes from the material, cite its source naturally (e.g. "
    "\"the Compass manual suggests...\"). If you go beyond the material, present it as "
    "general best practice WITHOUT naming a manual, and never invent figures, page "
    "numbers, or rules that aren't in the material.\n\n"
    "Retrieved material:\n{material}\n\n"
    "User question:\n{question}\n\n"
    "If the material doesn't cover the question, say so briefly and fall back to "
    "general best practice, framed as professional advice. "
    "If the user previously asked for something and now wants an alternative, use "
    "a DIFFERENT activity type and DIFFERENT source manuals from what you already suggested."
)

DEFAULT_REWRITE_INSTRUCTIONS = (
    "You rewrite the user's latest message into a single, self-contained "
    "search query for a document retrieval system about EU youth work, "
    "Erasmus+ and non-formal education. Resolve references (pronouns, "
    "\"yes\", \"the first one\") using the conversation. Keep the user's "
    "own key terms and acronyms. Output ONLY the query, no quotes, no preamble."
)

DEFAULT_TITLE_INSTRUCTIONS = (
    "You write a very short title (3 to 6 words) summarizing the topic "
    "of the user's message, for a list of past conversations in a "
    "youth-work assistant (EU youth work, Erasmus+, non-formal education). "
    "No quotes, no trailing punctuation, no preamble. Reply with ONLY the "
    "title, in the same language as the user's message."
)


def _section_only(section_path: str, title: str) -> str:
    """'Guide > Part B > Youth Exchanges' -> 'Part B > Youth Exchanges' ('' if none)."""
    sp = (section_path or "").strip()
    if title and sp.startswith(title):
        sp = sp[len(title):].lstrip(" >")
    return sp


def _with_section(pl: dict) -> str:
    """Child text with its document and section in front, for the reranker."""
    title = pl.get("title", "") or ""
    section = _section_only(pl.get("section_path", ""), title)
    head = title + (f" > {section}" if section else "")
    return f"{head}\n\n{pl.get('text', '')}" if head else pl.get("text", "")


LANG_NAMES = {"en": "English", "el": "Greek", "es": "Spanish", "mk": "Macedonian", "de": "German",
              "fr": "French", "it": "Italian", "pt": "Portuguese", "bg": "Bulgarian", "sr": "Serbian",
              "hr": "Croatian", "sl": "Slovenian", "ro": "Romanian", "pl": "Polish", "nl": "Dutch",
              "tr": "Turkish", "uk": "Ukrainian", "ru": "Russian", "sq": "Albanian", "ca": "Catalan"}


def _detect_language(text: str) -> str:
    """Language name of a user message, or '' when it is too short or unclear."""
    if sum(ch.isalpha() for ch in text or "") < 15:
        return ""
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0  # same answer every time
        best = detect_langs(text)[0]
    except Exception:
        return ""
    return LANG_NAMES.get(best.lang, "") if best.prob >= 0.9 else ""


def language_note(messages: list, prompt: str) -> str:
    """One closing line that names the language to answer in. Qwen3 tends to
    drift into English when the sources are English, so the prompt says it
    explicitly. Short turns ("yes") take the language of the last clear one."""
    lang = _detect_language(prompt)
    if not lang:
        for m in reversed(messages[:-1]):
            if m.get("role") == "user":
                lang = _detect_language(m.get("content", ""))
                if lang:
                    break
    if not lang:
        return ""
    return (f"The user wrote in {lang}. Write your whole answer in {lang}, unless they asked "
            f"for another language; keep document titles as they are.")


def default_profile(cfg: dict) -> dict:
    rag = cfg["rag"]
    return {
        "system_instructions": cfg["system_instructions"],
        "answer_guidance": DEFAULT_ANSWER_GUIDANCE,
        "rewrite_instructions": DEFAULT_REWRITE_INSTRUCTIONS,
        "title_instructions": DEFAULT_TITLE_INSTRUCTIONS,
        "max_history": int(cfg["llm"]["max_history"]),
        "retrieve_top_k": int(rag.get("retrieve_top_k", 50)),
        "sparse_top_k": int(rag.get("sparse_top_k", 50)),
        "hybrid_top_k": int(rag.get("hybrid_top_k", 50)),
        "use_sparse": bool(rag.get("use_sparse", True)),
        "use_reranker": bool(rag.get("use_reranker", True)),
        "max_parents": int(rag.get("max_parents", 4)),
        "max_parents_per_doc": int(rag.get("max_parents_per_doc", 2)),
        "use_query_rewrite": bool(rag.get("use_query_rewrite", True)),
        "rewrite_max_tokens": int(rag.get("rewrite_max_tokens", 80)),
        "guard_page_refs": bool(rag.get("guard_page_refs", True)),
    }


# --------------------------------------------------
# Chat Engine
# --------------------------------------------------

class ChatEngine:
    """
    RAG pipeline (Step 3 — hybrid small-to-big + rerank):

    User query
        -> rewrite to a standalone query (LLM, if multi-turn)
        -> dense embed (bge-m3, GPU via tei-embeddings)
           + sparse embed (BM25 via FastEmbed, CPU)
        -> Qdrant Query API on CHILD collection (gpt4youth_docs):
             prefetch dense (retrieve_top_k) + prefetch sparse (sparse_top_k)
             -> server-side RRF fusion -> hybrid_top_k candidates
           (use_sparse: false falls back to dense-only search)
        -> rerank (bge-reranker-v2-m3, tei-reranker)     [cross-encoder re-order]
        -> dedupe hits to their PARENTS (per-doc cap for diversity)
        -> fetch PARENT sections (gpt4youth_parents)     [rich context]
        -> build prompt + deterministic Sources list
        -> LLM chosen on the admin page (default: local vLLM / Qwen3-14B-AWQ,
           streaming, thinking disabled; or Mistral / OpenAI / Claude APIs)
    """

    def __init__(self):
        self.config = config

        self.qdrant = QdrantClient(
            url=QDRANT_URL, api_key=os.environ.get("QDRANT_API_KEY") or None)

        rag = self.config["rag"]
        self.child_collection = rag.get("collection_name", "gpt4youth_docs")
        self.parent_collection = rag.get("parent_collection_name", "gpt4youth_parents")
        self.retrieve_top_k = rag.get("retrieve_top_k", 50)   # dense prefetch size
        self.sparse_top_k = rag.get("sparse_top_k", 50)       # sparse prefetch size
        self.hybrid_top_k = rag.get("hybrid_top_k", 50)       # fused list size -> reranker
        self.use_sparse = rag.get("use_sparse", True)
        self.use_reranker = rag.get("use_reranker", True)
        self.max_parents = rag.get("max_parents", 4)
        self.max_parents_per_doc = rag.get("max_parents_per_doc", 2)
        self.use_query_rewrite = rag.get("use_query_rewrite", True)
        self.rewrite_max_tokens = rag.get("rewrite_max_tokens", 80)
        # Admin-tunable settings; a request may pass its own (published or draft).
        self.default_profile = default_profile(self.config)

        # Sparse query encoder (BM25, CPU, tiny). Loaded even when config.yaml
        # turns hybrid search off, so an admin can switch it on at run time;
        # without fastembed the engine runs dense-only.
        self._sparse_model = None
        try:
            from fastembed import SparseTextEmbedding
            self._sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_ID)
        except Exception as e:
            print(f"Sparse encoder unavailable ({e}); falling back to dense-only.")
            self.use_sparse = False

        self.model_name = self.config["llm"]["model_name"]
        self.default_llm = {
            "type": "local",
            "conn_id": "local",
            "conn_name": "Local (vLLM)",
            "model": self.model_name,
            "temperature": self.config["llm"]["temperature"],
            "max_tokens": self.config["llm"]["max_tokens"],
            "helpers": "local",
        }
        self.instructions = self.config["system_instructions"]

        # populated on every retrieval, rendered by the UI as citations
        self.last_sources = []
        self.last_context = ""

    # ---------------------------------------------------------------
    # Retrieval: hybrid child search -> rerank -> parent expansion
    # ---------------------------------------------------------------
    def _p(self, profile=None) -> dict:
        """This request's settings: the given profile over the defaults."""
        return {**self.default_profile, **(profile or {})}

    def _search_children(self, query: str, p: dict):
        """Return child hits: hybrid (dense+sparse, RRF) or dense-only."""
        qvec = tei_embed(query)  # bge-m3, 1024-dim (GPU via tei-embeddings)

        if p["use_sparse"] and self._sparse_model is not None:
            sq = next(iter(self._sparse_model.query_embed(query)))
            return self.qdrant.query_points(
                collection_name=self.child_collection,
                prefetch=[
                    Prefetch(query=qvec, using=DENSE_NAME,
                             limit=p["retrieve_top_k"]),
                    Prefetch(query=SparseVector(indices=sq.indices.tolist(),
                                                values=sq.values.tolist()),
                             using=SPARSE_NAME,
                             limit=p["sparse_top_k"]),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=p["hybrid_top_k"],
                with_payload=True,
            ).points

        return self.qdrant.query_points(
            collection_name=self.child_collection,
            query=qvec,
            using=DENSE_NAME,
            limit=p["retrieve_top_k"],
            with_payload=True,
        ).points

    def get_context(self, query: str) -> str:
        """Back-compat wrapper for the eval scripts. It stores the result on
        self, so it is NOT safe when one engine is shared by several users
        (the Streamlit app caches a single engine). The app uses retrieve()."""
        context, sources = self.retrieve(query)
        self.last_context, self.last_sources = context, sources
        return context

    def retrieve(self, query: str, profile=None):
        """Return (context_text, sources) for this query without touching
        shared state, so concurrent users cannot see each other's sources."""
        p = self._p(profile)
        try:
            child_hits = self._search_children(query, p)
            if not child_hits:
                return "", []

            # --- rerank stage: cross-encoder re-orders the fused candidates ---
            # bge-reranker scores (query, child_text) jointly, which is far more
            # accurate than fusion rank alone. If the reranker is unreachable we
            # fall back to the fused order rather than losing context entirely.
            if p["use_reranker"]:
                try:
                    # with the document and section in front, the reranker can tell a
                    # Youth Exchange deadline from a Capacity Building one
                    texts = [_with_section(h.payload or {}) for h in child_hits]
                    ranked = tei_rerank(query, texts)  # [{"index","score"}...] best-first
                    child_hits = [child_hits[r["index"]] for r in ranked]
                except Exception as e:
                    print(f"Rerank failed, falling back to fused order: {e}")

            # pick unique parents by (reranked) child order, with a per-document
            # cap so one big manual can't monopolise the context. Keep the matched
            # child text too -- the exact span that earned this parent's inclusion.
            chosen, per_doc, matched_excerpt = [], {}, {}
            for h in child_hits:
                pl = h.payload or {}
                pid = pl.get("parent_id")
                fname = pl.get("file_name", "")
                if not pid or pid in chosen:
                    continue
                if per_doc.get(fname, 0) >= p["max_parents_per_doc"]:
                    continue
                chosen.append(pid)
                matched_excerpt[pid] = pl.get("text", "").strip()
                per_doc[fname] = per_doc.get(fname, 0) + 1
                if len(chosen) >= p["max_parents"]:
                    break

            if not chosen:
                return "", []

            records = self.qdrant.retrieve(
                collection_name=self.parent_collection,
                ids=chosen,
                with_payload=True,
            )
            by_id = {r.id: r for r in records}

            blocks, sources = [], []
            for i, pid in enumerate(chosen, start=1):
                rec = by_id.get(pid)
                if not rec:
                    continue
                pl = rec.payload or {}
                title = pl.get("title", "") or pl.get("file_name", "")
                pages = _format_pages(pl.get("page_start"), pl.get("page_end"))
                section = _section_only(pl.get("section_path", ""), title)
                label = f"[{i}] {title}" + (f", section: {section}" if section else "")
                label += f", {pages}" if pages else ""
                blocks.append(f"{label}\n{pl.get('text','').strip()}")
                sources.append({
                    "n": i,
                    "title": title,
                    "file_name": pl.get("file_name", ""),
                    "pages": pages,
                    "section_path": pl.get("section_path", ""),
                    "source_link": pl.get("source_link", ""),
                    "text": pl.get("text", "").strip(),
                    "matched_excerpt": matched_excerpt.get(pid, ""),
                })

            return "\n\n".join(blocks), sources

        except Exception as e:
            print(f"RAG retrieval failed (Qdrant/TEI offline?): {e}")
            return "", []

    def format_sources(self, sources=None) -> str:
        """Deterministic Markdown 'Sources' block for the UI to append after the
        streamed answer. Guarantees citations regardless of the model.
        Pass the sources returned with the request; the no-argument form reads
        self.last_sources and is kept only for the eval scripts."""
        if sources is None:
            sources = self.last_sources
        if not sources:
            return ""
        lines = ["", "---", "**Sources**"]
        for s in sources:
            line = f"{s['n']}. {s['title']}"
            if s["pages"]:
                line += f" ({s['pages']})"
            if s["source_link"]:
                line += f" — {s['source_link']}"
            lines.append(line)
        return "\n".join(lines)

    def _llm(self, llm=None) -> dict:
        """Settings for the answer: the admin's choice, else config.yaml."""
        return {**self.default_llm, **(llm or {})}

    def _helper_llm(self, llm=None) -> dict:
        """Model for the small calls (query rewrite, titles). Defaults to the
        local model: fast, free, and no data leaves the server."""
        chosen = self._llm(llm)
        if chosen.get("helpers") == "same":
            return chosen
        return dict(self.default_llm)

    def _rewrite_query(self, messages: list, current_prompt: str, llm=None, profile=None) -> str:
        """Turn a possibly-context-dependent last message (e.g. "yes", "the
        second one") into a standalone search query, using the conversation.

        Uses the same vLLM model (no extra infra). Deterministic (temp 0),
        non-streamed, thinking disabled. Falls back to the plain concatenation
        if anything goes wrong or there\'s no real history to fold in."""
        p = self._p(profile)
        history = [m for m in messages[1:] if m["role"] in ("user", "assistant")]
        # Nothing to disambiguate against -> concatenation (== old behaviour).
        if not history:
            return self._build_retrieval_query(messages, current_prompt)

        convo = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in history[-(2 * p['max_history']):]
        )
        rewrite_instructions = p["rewrite_instructions"]
        user_block = (
            f"Conversation so far:\n{convo}\n\n"
            f"Latest user message:\n{current_prompt}\n\n"
            "Standalone search query:"
        )
        try:
            rewritten = llm_providers.complete(
                self._helper_llm(llm),
                [
                    {"role": "system", "content": rewrite_instructions},
                    {"role": "user", "content": user_block},
                ],
                max_tokens=p["rewrite_max_tokens"],
            )
            # Guard against a degenerate/empty rewrite.
            if len(rewritten) < 3:
                return self._build_retrieval_query(messages, current_prompt)
            return rewritten
        except Exception as e:
            print(f"Query rewrite failed, using concatenation: {e}")
            return self._build_retrieval_query(messages, current_prompt)

    def _build_retrieval_query(self, messages: list, current_prompt: str) -> str:
        recent = [m["content"] for m in messages[-4:] if m["role"] != "system"]
        recent.append(current_prompt)
        return " ".join(recent)
    

    def generate_title(self, first_user_message: str, llm=None, profile=None) -> str:
        """Short (3-6 word) conversation title from the first user message.
        One cheap, deterministic, non-streamed call on the same vLLM model
        (thinking disabled), mirroring _rewrite_query. Returns "" on any
        failure so the UI falls back to the truncated first message."""
        text = (first_user_message or "").strip()
        if not text:
            return ""

        title_instructions = self._p(profile)["title_instructions"]
        try:
            title = llm_providers.complete(
                self._helper_llm(llm),
                [
                    {"role": "system", "content": title_instructions},
                    {"role": "user", "content": text[:1000]},
                ],
                max_tokens=35,
            )
            # keep first line only; strip a stray "Title:" prefix / quotes / period
            title = title.splitlines()[0].strip() if title else ""
            if title.lower().startswith("title:"):
                title = title[6:].strip()
            return title.strip('"\'').rstrip(".").strip()
        except Exception as e:
            print(f"Title generation failed, UI will fall back: {e}")
            return ""

    # ---------------------------------------------------------------
    # Generation
    # ---------------------------------------------------------------
    def get_llm_response(self, messages, prompt, llm=None):
        """Back-compat for the eval scripts: returns only the text stream and
        leaves the sources on self.last_sources (not safe for concurrent users)."""
        stream, sources = self.get_llm_response_with_sources(messages, prompt, llm)
        self.last_sources = sources
        return stream

    def get_llm_response_with_sources(self, messages, prompt, llm=None, profile=None):
        """Return (text_stream, sources) for this request only. Used by the UI,
        where one cached engine serves every user at the same time.
        text_stream yields str chunks; after iterating, text_stream.meta has
        the model and token counts. `llm` overrides config.yaml (admin page)."""
        p = self._p(profile)
        if p["use_query_rewrite"]:
            retrieval_query = self._rewrite_query(messages, prompt, llm, p)
        else:
            retrieval_query = self._build_retrieval_query(messages, prompt)
        context_data, sources = self.retrieve(retrieval_query, p)

        # str.replace, not format(): the material and the question may hold braces.
        enhanced_prompt = (
            p["answer_guidance"]
            .replace("{material}", context_data if context_data else "(nothing retrieved)")
            .replace("{question}", prompt)
        )
        note = language_note(messages, prompt)
        if note:
            enhanced_prompt = enhanced_prompt.rstrip() + "\n\n" + note

        max_history = p["max_history"]
        # The system message always comes from this request's profile, so a
        # published change applies to conversations already under way.
        system_message = [{"role": "system", "content": p["system_instructions"]}]
        conversation_history = messages[1:-1][-(2 * max_history):]

        api_messages = (
            system_message
            + conversation_history
            + [{"role": "user", "content": enhanced_prompt}]
        )

        stream = llm_providers.stream_chat(self._llm(llm), api_messages)
        if p.get("guard_page_refs", True):
            # drop page numbers no retrieved section covers (src/engine/citation_guard.py)
            stream = GuardedStream(stream, sources)
        return stream, sources
