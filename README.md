# Jura Bot Compact

[![CI](https://github.com/farevalon/jura_bot_compact/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/farevalon/jura_bot_compact/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://farevalon.github.io/jura_bot_compact/)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

A legal research assistant built with **LangChain**, **OpenRouter** and **Streamlit**. It answers questions
from a knowledge base of legal documents (German and English) with **advanced RAG** (query translation,
metadata filters, hybrid search with Reciprocal Rank Fusion), **tool calling** (document search, deadline and
default-interest calculators) and numbered citations. Personal data can optionally be **pseudonymized**
before anything reaches a model.

It is the compact course-project version of [jura_bot](https://github.com/farevalon/jura_bot): one user, a
Chat tab and an Admin tab, and the same synthetic test documents.

> **Not legal advice.** Answers are AI-generated and can be wrong. The shipped documents are fictitious.

## For non-developers (short version)

1. Get an API key at [openrouter.ai](https://openrouter.ai/keys) and add a few dollars of credit.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and download this repository.
3. Copy `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
4. Run `uv run streamlit run main.py`; the app opens in your browser.
5. Ask a question in the **Chat** tab; change models, add documents and see costs in the **Admin** tab.

**Privacy and cost:** questions and document passages go to the AI provider through OpenRouter; with
pseudonymization on (the default), names, addresses and similar data are replaced first. A question usually
costs less than a cent. The full [user guide](https://farevalon.github.io/jura_bot_compact/user-guide/)
explains every screen.

## Quick start (developers)

```bash
uv sync                          # Python 3.12, dependencies, dev tools
cp .env.example .env             # set OPENROUTER_API_KEY
uv run streamlit run main.py
uv run python -m pytest          # tests: no network, no key
uv run pre-commit run --all-files
```

Deploy on [Render](https://render.com) with the included `render.yaml` blueprint (see
[Setup and deployment](https://farevalon.github.io/jura_bot_compact/setup/)).

## Features

| Area | What |
|---|---|
| RAG | per-page chunking with legal separators; query translation (multi-query, DE↔EN, step-back); `doc_type`/`language` filters; dense + BM25 search fused with RRF; switchable strategy |
| Tools | `search_legal_documents`, `calculate_deadline` (§§ 187–193 BGB), `calculate_statutory_interest` (§ 288 BGB), `list_documents` |
| Security | input/upload validation, prompt-injection detection, passages as data, system-prompt canary, rate limit, optional pseudonymization |
| UI | chat with live progress, tool-call steps, RAG visualisation, charts, sources, export (JSON/CSV/Markdown/PDF), help |
| Admin | 5 chat models from different vendors, 2 embedding models, uploads, usage and cost, retrieval evaluation (A/B) |

## Structure

```text
main.py                  Streamlit entry point (Chat and Admin tabs)
prompts/                 system and query-translation prompts
knowledge/               legal documents + manifest.json (types, gold questions)
src/jura_bot_compact/
  core/                  config, LLM/embedding factory, prompts, usage tracking
  retrieval/             knowledge base, hybrid search, evaluation
  chat/                  tools, tool-calling loop, safety checks
  privacy/               pseudonymizer
  ui/                    message rendering, export
tests/                   pytest + AppTest, with fake models
docs/                    MkDocs site (GitHub Pages, Read the Docs theme)
```

## Documentation

**<https://farevalon.github.io/jura_bot_compact/>**: [user guide](docs/user-guide.md),
[setup and deployment](docs/setup.md), [architecture](docs/architecture.md) (RAG, tool calling, security,
limitations, improvements), [development](docs/development.md), [requirements map](docs/requirements.md),
API reference and [changelog](CHANGELOG.md).

## Contributors

- [farevalon](https://github.com/farevalon), with Claude Code

## License

[MIT](LICENSE). The documents in `knowledge/` are fictitious test data from jura_bot.
