# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**This file is PUBLIC (committed, mirrored to GitHub).** Deployment-specific and sensitive notes — server
paths, hostnames, accounts, remotes and push procedure, live state, known weaknesses — live in
`CLAUDE.local.md` (gitignored, loaded alongside this file when present). Never move such content here.

## Project Overview

**GPT4YOUTH** is an Erasmus+ EU-funded RAG chatbot that helps youth workers plan workshops, navigate EU programmes (Erasmus+, ESC), and support young people. Answers come by default from **Qwen3-14B-AWQ** served via **vLLM**; admins can switch to Mistral / OpenAI / Claude / any OpenAI-compatible API from the UI. Retrieval: **Qdrant** with **hybrid search** (bge-m3 dense + BM25 sparse) and a **bge-reranker-v2-m3** cross-encoder (via TEI). UI: **Streamlit** behind **oauth2-proxy + Keycloak**, with an approval gate and an **Admin console** (users, models, versioned assistant settings, document library, site texts, quality tests, usage, feedback). All on Docker Compose on a single GPU server. The chatbot retrieves raw material/inspiration and the LLM *generates* content — the PDFs are not Q&A sources, so "correct" retrieval means surfacing usable, specific material. Primary use is CREATION of material/ideas.

See [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) for history and roadmap (it stops at Step 3 and predates
the auth/admin work — this file is more current). This file is not a changelog.

## Running the Stack

```bash
docker compose up -d                                          # everything (incl. oauth2-proxy)
docker compose up -d tei-embeddings tei-reranker vllm-engine  # just GPU services
docker compose stop vllm-engine tei-embeddings tei-reranker   # free the GPU
docker compose start vllm-engine tei-embeddings tei-reranker  # resume
docker compose logs -f streamlit-ui
docker compose restart streamlit-ui   # after editing src/engine/*, src/ingestion/* or config.yaml
```
- Prefer `stop/start` over `down` (down forces a slow re-create / re-pull).
- UI code is live-synced (`. -> /app`) and Streamlit reloads `src/ui/*` on the next run, but anything
  cached by `@st.cache_resource` (the `ChatEngine`, `init_store()`, the library/quality/retention
  worker threads) needs the restart.
- `config.yaml` is only the **factory default** (it seeds assistant-settings version 1). The LIVE
  instructions/search settings are a published version in the DB (Admin → Instructions and search).
  Editing `system_instructions` or `rag.*` in config.yaml does NOT change live answers. See "Configuration".
- Adding a Python dep to the UI = edit `requirements.txt` + `docker compose up -d --build streamlit-ui`.
  `requirements.txt` is the APP's list only (pinned; no torch/vLLM — those live in their own images).
- The Dockerfile patches Streamlit's static `index.html` title and favicon at build time (from
  `src/ui/brand/favicon.png.b64`), so brand/title changes there need a rebuild.
- Bind-mount paths are baked into containers at creation: after moving the project folder use `down` + `up -d`.
- Images are pinned by tag + digest: `vllm/vllm-openai:v0.33.0`, `qdrant/qdrant:v1.20.0` (storage is in
  1.20 format — never go below 1.20), `oauth2-proxy v7.7.1`. TEI is `cuda-1.9` (tag only). Upgrade deliberately.

**Local dev (no Docker UI, no proxy):** `docker compose up -d qdrant tei-embeddings tei-reranker` (+ `vllm-engine`),
export `QDRANT_API_KEY` and `GPT4YOUTH_DEV_USER=<email>` (without a trusted identity the app stops with
"We could not confirm who you are"), then `streamlit run src/ui/chatbot_backend.py --server.port 8505`.
Put the same email in `GPT4YOUTH_ADMINS` to see the Admin view. `RUNNING_IN_DOCKER` switches URLs.

## Models & services (all HTTP)

`src/engine/tei_client.py` is the shared client for the two TEI services (used by ingestion, the Library
worker and the engine, so ingest-time and query-time dense vectors come from the SAME bge-m3):
- `embed(texts)` -> 1024-dim dense via `tei-embeddings` `/embed` (batched <=32).
- `rerank(query, texts)` -> `[{"index","score"}...]` via `tei-reranker` `/rerank` (batched <=32).
Sparse (BM25) uses **FastEmbed** (`Qdrant/bm25`, CPU, no model weights) everywhere; Qdrant applies IDF
server-side via the collection's sparse `modifier: IDF`.

**LLM calls go ONLY through `src/engine/llm_providers.py`** — `stream_chat(llm, messages)` for answers,
`complete(llm, messages, max_tokens)` for helpers/tests. Never create an OpenAI/Anthropic client in
`rag_engine.py` or the UI. The `llm` dict (type, conn_id, conn_rev, base_url, api_key, model,
temperature, max_tokens, effort, helpers, claude_fallbacks) is resolved per request by
`connection_store.current_llm()`. Connection types: `local` (vLLM), `mistral`, `openai`, `anthropic`
(official SDK, Claude 5: no temperature, `output_config.effort`, optional server-side fallback beta),
`openai_compat`. Clients are cached per `(conn_id, conn_rev)`; admin-page probes are never cached.
- **Qwen3 thinking** is controlled per model, not hard-coded: `connection_models.effort == "think"` on a
  `local` model turns `enable_thinking` on for STREAMED answers only (`max_tokens` raised to >= 6000;
  `strip_thinking()` hides the `<think>` block from users). Helper calls (query rewrite, titles, tests)
  always send `enable_thinking: False`. Keep that split if you add a call. Thinking roughly doubles answer time.
- Error text from providers is passed through `scrub()` / `_friendly()` so keys never reach the UI or logs.

## Ingestion — two paths into the SAME index

### A. Admin → Library (normal path, website, no shell)
`src/ui/library_pages.py` (UI) → `src/ui/library_store.py` (SQLite `library_docs/jobs/snapshots` +
ONE background worker thread) → `src/ingestion/indexer.py` (reuses `ingest_pdfs`/`pdf_processing`).
- Upload PDF (<=50 MB, rejects near-textless scans, warns on duplicate sha256) + metadata form → job queue,
  one document at a time (shared GPU). Edit metadata = automatic re-index. Remove = points deleted and the
  PDF moved to `data/raw_pdfs/removed/` (can be "Put back"). Jobs survive restarts.
- "Check against the index" (`sync`) imports documents indexed from the command line into `library_docs`
  and flags PDFs in the folder that are not indexed. Runs automatically on first open if the table is empty.
- Snapshots (admins): Qdrant snapshots of both collections, newest 3 kept, restore needs typing RESTORE.

### B. Command line (catalog-driven, host `.venv`)
```bash
python3 src/ingestion/build_catalog.py                 # PDFs + partner xlsx -> docs_catalog.xlsx
python3 src/ingestion/ingest_pdfs.py                   # -> two Qdrant collections
python3 src/ingestion/ingest_pdfs.py --reset           # ONLY on vector-schema / embedding-model change
```
- Needs `fastembed`, `openpyxl`, `transformers`, `langchain-text-splitters`, `PyMuPDF`, `langdetect`;
  qdrant + tei-embeddings up; reads `QDRANT_API_KEY` from `.env` automatically.
- `catalog.py` schema/loader; `build_catalog.py` merges partner metadata; `pdf_processing.py` ->
  pages/TOC -> parent(~1000tok, 120 overlap)/child(~180tok, 30 overlap) chunks.
- PDFs with no bookmarks (e.g. the Erasmus+ and ESC guides) get a TOC built from layout
  (`pdf_processing.headings_toc`: recurring bold lines larger than body text, max 2 levels). This feeds
  `section_path`, so it only takes effect for a document after it is re-indexed.
- Child points have NAMED vectors `dense` (bge-m3 via TEI) + `sparse` (BM25). Upserts in batches of 256
  (Qdrant 32MB/request cap). `QdrantClient(timeout=180)` (300 in `indexer.py`).
- Re-running WITHOUT `--reset` re-processes every catalogued PDF and, per doc, deletes its old points
  (by `document_id` = uuid5 of `file_name`) before upserting. It does NOT remove docs that disappeared:
  deleting or RENAMING a PDF leaves its old points. PDFs not in the catalog are skipped unless `--allow-missing`.
- `parse_pdf.py` — legacy single-PDF inspector (old flat chunking), not part of the pipeline.

### ⚠ The two paths keep metadata in DIFFERENT places
Website edits live in SQLite `library_docs` (+ Qdrant payload) and are NOT written to
`data/metadata/docs_catalog.xlsx`; the CLI reads only the xlsx. Consequences:
- CLI re-ingest overwrites the Qdrant payload of catalogued docs with xlsx values (website edits lost
  from search; `library_docs` still shows them until re-indexed from the Library).
- Website-only uploads are not in the catalog → the CLI skips them (fine), but `--reset` wipes them
  from the index (PDFs stay; re-index them from the Library).
- Prefer the Library for day-to-day changes. If you must use the CLI, run "Check against the index" after.

### Catalog / metadata fields — what actually affects retrieval
- `title`, `tags` (+ the PDF's own or layout-built TOC -> `section_path`) form the contextual header
  (`pdf_processing.contextual_header`) prepended to each child for BOTH dense and sparse embedding.
  Edits to these change retrieval (re-index required).
- `language` is NOT embedded; it gates ingestion: values outside `catalog.SUPPORTED_LANGS`
  (`en es de fr it pt nl`) are skipped (CLI: log WARNING). The Library form only offers those.
- `title`, `pages` and `source_link` are shown in the Sources block.
- `summary`, `doc_type` (Library: manual/guide/toolkit/report/course/other), `country`, `who_it_helps`,
  `how_it_helps`, `year` are stored in the payload but NOT used in retrieval.
- `tags` parsing (`pdf_processing.parse_tags`): the FIRST separator present wins, in order
  `\n , ; | •`. The Library form expects commas.
- `file_name` is the join key everywhere (catalog, `library_docs`, `document_id`).
- CLI path only: `build_catalog.py` fuzzy matching has copied the WRONG document's metadata onto a new
  PDF (twice) — always review rows flagged `<source> fuzzy? (score)` / `MANUAL - fill me`.

Sanity-check (Qdrant requires its API key):
```bash
set -a; . ./.env; set +a
curl -s -H "api-key: $QDRANT_API_KEY" localhost:6343/collections/gpt4youth_docs | python3 -m json.tool | grep -A3 -E '"dense"|"sparse"'
docker compose exec -w /app streamlit-ui python -m eval.verify_ingestion   # orphans, payload completeness
```

## Required `.env` (see `.env.example`; never commit `.env`)
```
HF_TOKEN, VLLM_API_KEY
QDRANT_API_KEY                # REQUIRED: compose fails without it (openssl rand -hex 32)
HF_CACHE_DIR                  # absolute path of the HF cache; compose fails loudly if unset
GPU_MEM_UTIL                  # e.g. 0.20 (~Qwen3-14B-AWQ fits); the GPU may be shared, agree changes
MAX_MODEL_LEN=24576
KC_CLIENT_SECRET, OAUTH2_COOKIE_SECRET          # oauth2-proxy <-> Keycloak
GPT4YOUTH_ADMINS=a@x,b@y      # always-approved admins; cannot be blocked/demoted/deleted from the UI
GPT4YOUTH_SECRET_KEY          # Fernet master key for API keys stored in the DB. Lose it = every stored key
                              # must be re-entered. Keep a copy somewhere safe.
GPT4YOUTH_RETENTION=on        # daily clean-up; needs working mail settings below
GPT4YOUTH_SMTP_HOST, GPT4YOUTH_MAIL_FROM        # approval + retention-warning emails
GPT4YOUTH_KC_CLIENT_ID, GPT4YOUTH_KC_CLIENT_SECRET   # optional: Keycloak manage-users service account
```
Optional: `MISTRAL_API_KEY`/`OPENAI_API_KEY`/`ANTHROPIC_API_KEY` (imported ONCE as env-backed connections;
normally keys are entered on Admin → Model), `GPT4YOUTH_DB_PATH`, `GPT4YOUTH_PDF_DIR`, `GPT4YOUTH_DEV_USER`
(local dev only — never in production), `TEI_EMBED_URL`, `TEI_RERANK_URL`, `VLLM_API_BASE`.
`streamlit-ui` only receives the variables listed in its compose `environment:` block — add new ones there.

## Architecture

```
Browser -> reverse proxy (TLS) -> oauth2-proxy (Keycloak OIDC) -> Streamlit (src/ui/chatbot_backend.py)
             identity = X-Forwarded-Email/-User  -> access gate (users.status)  -> Chat | Admin view
Chat turn:
  current_llm()  (connection_store: admin default, else local vLLM)
  ps.live()      (profile_store: published instructions + search settings)
  -> ChatEngine.get_llm_response_with_sources(messages, prompt, llm, profile)   (src/engine/rag_engine.py)
     -> _rewrite_query()  (helper LLM, temp 0, thinking off, if history; else concatenation)
     -> retrieve():  dense (bge-m3/TEI) + sparse (BM25)  -> Qdrant prefetch x2 -> RRF
                     rerank on "title > section\n\nchild text"   [falls back to fused order]
                     dedupe -> unique PARENTS (max_parents_per_doc, max_parents) -> fetch parents
     -> answer_guidance with {material}/{question}  + language_note() (langdetect: "answer in Greek")
        + system_instructions + last 2*max_history messages
     -> llm_providers.stream_chat()  -> GuardedStream (citation_guard: drop unsupported page refs)
  <- UI appends engine.format_sources(sources), persists the turn, access.log_usage(meta)
  -> after the FIRST answer of a new chat: generate_title() (helper LLM) -> rename
```

Key decisions:
- **One cached `ChatEngine` serves all users**: use `retrieve()` / `get_llm_response_with_sources()`, which
  keep sources per request. `get_context()` / `get_llm_response()` / `last_sources` exist only for the
  eval scripts and are NOT safe for concurrent users.
- Hybrid fusion is SERVER-SIDE (Qdrant Query API prefetch + FusionQuery.RRF) — no client-side merge.
- The reranker scores the child text WITH its document title and section in front (`_with_section`), so it
  can tell e.g. a Youth Exchange deadline from a Capacity Building one. Parent-dedupe walks that order.
- `max_parents` controls final context size; change it only deliberately (it confounds A/B evals).
- Toggles `use_sparse` / `use_reranker` / `use_query_rewrite` / `guard_page_refs` are per-profile, so
  they can be switched from the Admin page without a restart.
- Helper calls (rewrite, titles) use the local model unless an admin picks "Same model as the answers".
- Graceful degradation: sparse encoder, reranker, query-rewrite, title generation each fall back rather
  than fail. Retrieval errors return empty context. An unusable admin model choice (connection disabled,
  key missing/undecryptable) silently falls back to local vLLM.
- `citation_guard.py` only DELETES page references outside the retrieved sections' page ranges (never adds
  text); recognises EN/ES/EL/MK forms; streamed with a 48-char hold-back. The Sources block is untouched.
- Behavioural rules live in TWO fields that must stay in sync: `system_instructions` and
  `answer_guidance` (which restates them per turn). Both are versioned in the DB; their factory defaults
  are `config.yaml` and `DEFAULT_ANSWER_GUIDANCE` in `rag_engine.py`.

## Chat persistence, identity & access (`src/ui/`)
- `chat_store.py` owns conversations/messages. SQLite file `data/gpt4youth_chats.db` (override
  `GPT4YOUTH_DB_PATH`), shared host/container via the bind mount. WAL, foreign keys ON, one short-lived
  connection per operation. Schema: `conversations(id, user_id, title, created_at, updated_at)`,
  `messages(conversation_id -> CASCADE, seq, role, content, created_at)`, UNIQUE(conversation_id, seq).
- **Every** chat_store function takes `user_id` and checks ownership in SQL (`... AND user_id = ?`).
  Keep that for any new function.
- The system prompt is NOT stored; the live profile's `system_instructions` is applied per request, so
  published changes apply to old chats. `seq` therefore equals session-list index minus 1 — the Edit
  button (`truncate_from(conv_id, i - 1, user_id)` + `content.clear_from(...)`) and ratings rely on it.
- Assistant messages are stored WITH the appended Sources block and sent back to the LLM as history.
- Lifecycle: conversation created lazily on the first user message (provisional title = the message);
  titles truncated to 80 chars in storage, `TITLE_DISPLAY_LEN` (28) in the sidebar.
- Gotcha: if generation raises, the user message is already persisted with no reply; `process_query()`
  returns False (no immediate rerun), but the next interaction re-fires it while the last message is `user`.
- **Identity** (`get_current_user()`): trust ONLY headers that oauth2-proxy sets from the validated token
  (`X-Forwarded-Email` / `X-Forwarded-User`; see the comment there). Never add other identity headers.
  Fallback `GPT4YOUTH_DEV_USER` (local dev only), else the app stops.
- **Access gate** (`access_store.py`): first sign-in creates `users(status='pending', role='user')`; the user
  sees a waiting page that polls every 15 s. `revoked` = "Access removed". Roles: `user`, `editor`
  (Instructions and search, Library, Site texts), `admin` (everything). Every admin action re-checks the role.
- `import chat_store as store` (and the other stores) works only because Streamlit puts the script dir
  on `sys.path`; tests insert `src/ui` themselves.

## Admin console (`admin_pages.py`, `console_pages.py`, `library_pages.py`)
Grouped sidebar menu; each page is an `@st.fragment`; current page kept in `?admin=<key>`.
| Page | Roles | Backed by | What it does |
|---|---|---|---|
| Users | admin | `access_store`, `retention` | approve/decline/block, roles, pre-approve emails, delete account now (erasure), per-user audit |
| Activity log | admin | `audit_log` | last 200 admin actions, CSV |
| Model | admin | `connection_store`, `llm_providers` | connections + encrypted keys, offered models, the ONE global default model |
| Instructions and search | admin, editor | `profile_store` | versioned instructions + search settings; try vs live; save; publish (= rollback) |
| Quality tests | admin | `quality_store` | <=25 test questions, background run on live model+profile, mark Good/Needs work |
| Library | admin, editor (snapshots: admin) | `library_store`, `indexer` | see Ingestion A |
| Site texts and pages | admin, editor | `content_store` | notice banner, welcome, starters, help & privacy Markdown (`{contact}`, `{model_note}`) |
| Usage | admin | `usage_log` | questions/day, answers & tokens per model, top users, CSVs |
| Feedback | admin | `feedback` | 👍/👎 + comments with question/answer copied in, CSV |

- **Model choice is global**: "Use this for everyone" writes `settings['defaults'] = {conn_id, model, helpers,
  claude_fallbacks}`; it applies to every user's next answer, to Quality runs and to the live side of
  "Try it". There is no per-user model choice and no per-user key: external usage is billed to the
  project's key (token counts on the Usage page).
- API keys: Fernet-encrypted in `connections.key_enc` (+ last-4 hint); decrypted in memory per call; a new
  key is tested before it is saved. Without a valid `GPT4YOUTH_SECRET_KEY` keys cannot be stored.
- With an external provider the question, retrieved passages and recent conversation leave the server;
  the privacy page's `{model_note}` follows the current model automatically.
- Profile versions: `profile_versions(id, created_at, created_by, note, data JSON)`, live id in
  `settings['live_profile']`. Missing keys in a version fall back to the factory profile. Fields and
  validation ranges: `profile_store.TEXT_FIELDS / NUMBER_FIELDS / SWITCH_FIELDS` — to add a tunable,
  add it there AND to `rag_engine.default_profile()`.
- CSV exports are UTF-8 with BOM (Excel + Greek); times shown in Athens time (`timefmt.py`).
- Theme: `.streamlit/config.toml` (light + dark, brand colours) + `theme.py` (logo, avatars, welcome,
  EU emblem, CSS). Brand images and the Orbitron font are base64 text in `src/ui/brand/*.b64`, decoded to
  a temp dir at startup — no external font/CDN calls. `toolbarMode = "viewer"`, `showErrorDetails = "none"`.

### Data retention (`retention.py`, daily thread, only if `GPT4YOUTH_RETENTION=on`)
usage + audit logs deleted after 24 months; accounts with no sign-in for 24 months deleted with their
chats ONLY if a warning email was accepted >= 30 days earlier (no email, no deletion; env admins never);
orphan conversations after 24 months; ratings kept (email removed on account deletion); optional
deletion of unused Keycloak accounts (the project's realm only). Dry run: `python src/ui/retention.py`.

## Configuration (src/config.yaml = FACTORY defaults; override via src/config.local.yaml)

`config.yaml` seeds profile **version 1** and `ChatEngine.default_llm`. What users actually get is the
published version (Admin → Instructions and search shows which; `profile_versions` / `settings['live_profile']`).

| Key | Factory value | Purpose |
|-----|---------|---------|
| `llm.model_name` | `Qwen/Qwen3-14B-AWQ` | Must match vLLM `--model`; the `local` connection's model |
| `llm.temperature` / `max_tokens` | 0.7 / 8192 | defaults; per-model overrides on Admin → Model |
| `llm.max_history` | 12 | turn PAIRS: last `2*max_history` messages go to the LLM and the rewriter |
| `rag.collection_name` / `parent_collection_name` | `gpt4youth_docs` / `gpt4youth_parents` | not in the profile |
| `rag.retrieve_top_k` / `sparse_top_k` / `hybrid_top_k` | 50 / 50 / 50 | dense / sparse prefetch, fused size |
| `rag.use_sparse` / `use_reranker` / `use_query_rewrite` | true | A/B toggles |
| `rag.guard_page_refs` | (absent -> true) | citation guard |
| `rag.rewrite_max_tokens` | 150 | rewrite call cap |
| `rag.max_parents` / `max_parents_per_doc` | 6 / 2 | context size / source variety |
| `system_instructions` | (long) | persona, scope, safety, Attribution Honesty, Activity Completeness, Variety in Follow-ups |

Code fallbacks in `default_profile()` / `ChatEngine.__init__` differ (`max_parents` 4, `rewrite_max_tokens` 80) —
only used if a key is removed. `src/config.yaml.example` is stale (Llama / `eu_job_market`).
Context budget: system prompt + 24 history msgs (with Sources blocks) + N parents (~1k tok each) + output
(8192; >= 6000 with thinking) must fit `MAX_MODEL_LEN` (24576). Check this when raising `max_parents`.

## Qdrant collections (hybrid; API key required)
- `gpt4youth_docs` — child chunks. Named vectors `dense` (bge-m3 1024, Cosine) + `sparse` (BM25, IDF). Searched.
- `gpt4youth_parents` — parent sections (~1000 tok), single unnamed dense vector. Fetched by `parent_id`. Never searched.
- Knowledge base: ~50 PDFs, mostly `language=en`.
- Old `eu_job_market` (flat, 384-dim) unused — don't build against it (TODO/verify: still present?).

Child payload: `document_id, file_name, title, summary, tags[], country, language, doc_type, who_it_helps,
how_it_helps, source_link, year, chunk_index, text, parent_id, section_path, page_start, page_end,
token_count` (`text` is the raw chunk, without the contextual header). Parent payload: `document_id,
file_name, parent_id, parent_index, text, section_path, page_start, page_end, title, source_link`.

## SQLite: the whole app state is ONE file
`data/gpt4youth_chats.db` holds chats AND `users, settings, audit_log, usage_log, connections,
connection_models, profile_versions, library_docs, library_jobs, library_snapshots, feedback, quality_*,
retention_warnings`. Personal data: gitignored, never in any repo, keep file mode `0600`.

## Tests (`tests/`, no services needed, temporary DB, no mail/Keycloak)
```bash
.venv/bin/python -m unittest discover -s tests -v   # test_citation_guard.py (17 cases, stdlib only)
.venv/bin/python tests/test_admin_users.py          # users/roles/pre-approval/erasure (script, prints "all checks passed")
.venv/bin/python tests/test_retention.py            # retention plan/run (expected "OSError" lines = failure-path checks)
```

## Evaluation (`eval/`)
```bash
docker compose exec -w /app streamlit-ui python3 -m eval.run_pipeline --run-name <name> --sleep 0.3
python3 -m eval.check_run --run <name>       # sanity-check before paying for judging
python3 -m eval.judge --run <name>            # host, needs ANTHROPIC_API_KEY, ~€1
python3 -m eval.report <baseline-run> <name>
```
- ⚠ `run_pipeline` builds a bare `ChatEngine()` → **local model + config.yaml factory profile**, NOT the
  admin's model or the published profile. Results don't describe what users get unless you mirror the
  live settings. For live-config checks use Admin → Quality tests.
- `eval/questions.jsonl`: ~70 EN-only questions, no gold labels. Judge = Claude via Anthropic API
  (default `claude-sonnet-4-6`, `--model` to override); never the served model. Noise ~±0.1; delta >= ~0.15 is real.
  Best judged run = `step3_hybrid`; all judged runs predate the scale-up to ~50 PDFs — re-baseline before comparing.
- Harness is SINGLE-TURN -> query rewriting / Variety in Follow-ups are invisible; validate in the UI.
- Criteria: context_usefulness, groundedness, specificity, source_attribution, actionability.
  For a CREATION tool, specificity + actionability matter most.
- Read-only tools: `eval.inspect_qdrant`, `eval.verify_ingestion` (run inside streamlit-ui; pick up `QDRANT_API_KEY`).

## Git
- Feature branches off `dev`, one per step; `main` for releases. Deploys are committed on `deploy/<date>`
  branches bundling merge requests (!1 security, !2 admin+model choice, !3 connections/keys/versioned
  settings/Editor, !4 library+new look, !5 site texts/ratings/quality/CSV/dark mode).
- Remotes and the push procedure: see `CLAUDE.local.md`. Commit or push only when asked. The code is public:
  never commit `.env`, API keys, the Fernet master key, the DB, personal data, or `CLAUDE.local.md`.
- Licence: code AGPL-3.0-or-later (`LICENSE`), docs CC-BY-SA-4.0 (see README). Running a modified version as a
  network service obliges offering its source.
- Tags: `v0.2` (baseline), `v0.3` (Step 2), `v0.4` (Step 3). (`v0.1.0`, `v0.20` also exist — TODO/verify.)
- Gitignored: `CLAUDE.local.md`, `docs/*` except `docs/PROJECT_STATE.md`, all of `data/` (PDFs,
  `data/metadata/*` incl. docs_catalog.xlsx, the DB), `qdrant_storage/`, `.env`, `src/config.local.yaml`,
  `eval/results/*.jsonl` except `*_judged.jsonl`. A fresh clone has no catalog, PDFs, DB or chat history.
- `data/` is a separate private repo (details in `CLAUDE.local.md`); the code repo ignores it.
- `.dockerignore` excludes `data/`, `qdrant_storage/`, `*.db`, `.env`, `eval/results/` from the image
  (the bind mount provides them at runtime).

## Port map (everything bound to 127.0.0.1 — never publish on 0.0.0.0: Docker bypasses ufw)
| Service | Host | Container |
|---|---|---|
| vLLM (Qwen3-14B-AWQ) | 127.0.0.1:8005 | 8005 |
| Qdrant HTTP / gRPC | 127.0.0.1:6343 / 6344 | 6333 / 6334 |
| TEI embeddings (bge-m3) | 127.0.0.1:8090 | 80 |
| TEI reranker (bge-reranker-v2-m3) | 127.0.0.1:8091 | 80 |
| Streamlit UI | not published (`expose: 8505`) | 8505 |
| oauth2-proxy | not published; reached by the reverse proxy over an external Docker network | 4181 |

Containers: `vllm-engine`, `tei-embeddings`, `tei-reranker`, `qdrant-gptforyouth`, `streamlit-gptforyouth`,
`oauth2-proxy-gpt4youth`. In Docker the engine reaches services by name (`RUNNING_IN_DOCKER=true`).
