# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Jura Bot Compact: a single-user Streamlit research assistant for German anti-discrimination law (AGG), a course
project and the compact version of
[jura_bot](https://github.com/farevalon/jura_bot). LangChain + OpenRouter (OpenAI-compatible `ChatOpenAI`),
advanced RAG, four tools, optional rule-based pseudonymization. Deployed on Render via `render.yaml`.
Keep it simple: no multi-user features, one Chat tab and one Admin tab.

## Commands

```bash
uv sync                                     # app + dev tools
uv run streamlit run main.py                # the app (needs OPENROUTER_API_KEY in .env)
uv run python -m pytest                     # all tests; no network or key needed
uv run python -m pytest tests/test_chat.py::test_agent_stops_after_max_steps   # a single test
uv run python -m pytest --cov --cov-report=term-missing
uv run pre-commit run --all-files           # exactly what CI's lint job runs (plus pytest)
uvx --with-requirements docs/requirements.txt mkdocs build --strict           # docs site
```

CI jobs (`.github/workflows/ci.yml`) must keep these names: `lint`, `test (ubuntu-latest)`,
`test (windows-latest)`, `docs`. `pages.yml` publishes the docs to GitHub Pages.

## Architecture

`main.py` wires the UI only; logic is in `src/jura_bot_compact/`:

- `core/config.py`: every setting (models, chunking, limits, `RATE_LIMIT`, paths). `ROOT` is the repo root.
- `core/llm.py`: the only factories, `get_chat_model` and `get_embeddings` (custom `OpenRouterEmbeddings`
  via `requests` so usage/cost is recorded). Tests monkeypatch these two module attributes.
- `retrieval/knowledge_base.py`: pages (`<!-- page -->` in TXT) → per-page chunks with metadata
  `source/page/doc_type/language` → NumPy vectors + BM25. Doc types come from `manifest.json` in each folder
  (`knowledge/`, and `knowledge/uploads/` for uploads, gitignored). `fingerprint()` drives automatic rebuilds.
- `retrieval/search.py`: query translation → filters → dense and/or BM25 per variant → RRF; returns a
  `SearchTrace` that the UI visualises.
- `chat/tools.py`: tools built per question around a `ToolContext`; they return text for the model and append
  structured data to `ctx.steps` (rendered by `ui/views.py`). Citations are numbered across searches in
  `ctx.sources`.
- `chat/agent.py`: manual tool-calling loop (`bind_tools`, `ToolMessage`), capped at `MAX_TOOL_STEPS`.
- `chat/safety.py`: validation, injection patterns, `<passage>` wrapping, canary leak check, `RateLimiter`.
- `privacy/pseudonymizer.py`: when enabled, documents are masked before embedding and questions/history before
  the agent; `main.answer()` re-identifies the answer and sources for display. The knowledge base and the
  pseudonymizer are cached together in `load_knowledge_base` (`st.cache_resource`).

Prompts are in `prompts/*.md` (`---HUMAN---` splits system/human); `tests/test_core.py` checks placeholders.
- `evaluation/`: `retrieval.py` (hit@1/5/10, MRR per strategy) and `judge.py` (LLM judge + string checks) on
  jura_bot's 20 questions in `evaluation/questions_{en,de}.json`.

Data: `knowledge/` is jura_bot's `agg_cases_v1` corpus, kept identical (101 documents, 343 pages: German
`agg.txt` + English `c001`–`c100`) so results compare with jura_bot; don't add documents there (use uploads or
`docs/examples/`). The questions must never go into the knowledge base. `.temp/` (gitignored) is a local copy
of jura_bot's data.

## Conventions

- Commits follow Conventional Commits (`feat(scope): subject`), enforced by the `commit-msg` hook; every file
  needs licence info via `REUSE.toml` (`reuse lint` hook): code MIT, `knowledge/` and
  `evaluation/` EUPL-1.2 (from jura_bot), `knowledge/agg.txt` `LicenseRef-amtliches-Werk`.
- Tests use `FakeEmbeddings` and `FakeToolModel` from `tests/conftest.py`; never call the network in tests.
- Logs contain ids, counts and timings, never question, answer or document text.
- Keep `docs/` (user guide, architecture, requirements map) and the README in step with behaviour changes;
  `CHANGELOG.md` needs an LLM-usage line per PR.
- `.claude/skills/developing-with-streamlit` and `.agents/skills/...` are symlinks into the installed Streamlit;
  don't edit them. `setup_project.py` is the one-off bootstrap script, not part of the app.
