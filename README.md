# Jura Bot Compact

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![REUSE status](https://img.shields.io/badge/REUSE-compliant-green)](https://reuse.software/)
[![Project status: WIP](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#wip)
[![CI](https://github.com/farevalon/jura_bot_compact/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/farevalon/jura_bot_compact/actions/workflows/ci.yml)
[![Docs](https://github.com/farevalon/jura_bot_compact/actions/workflows/pages.yml/badge.svg?branch=main)](https://farevalon.github.io/jura_bot_compact/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-%23FE5196?logo=conventionalcommits&logoColor=white)](https://www.conventionalcommits.org/en/v1.0.0/)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-blue)](CITATION.cff)

A legal research assistant for **German anti-discrimination law** (Allgemeines Gleichbehandlungsgesetz,
AGG), built with **LangChain**, **OpenRouter** and **Streamlit** and deployed in the cloud (Render). You
describe a case; it lists the **most similar case notes and AGG sections** with their similarity, then assesses
the case with **advanced RAG** (query translation, metadata filters, hybrid search with Reciprocal Rank Fusion),
**tool calling** (document search, deadline calculator, compensation frame under § 15 (2) AGG) and numbered
citations. You can add your own case notes and further German federal laws. Personal data can optionally be
**pseudonymized** before anything reaches a model.

It is the compact course-project version of [jura_bot](https://github.com/farevalon/jura_bot): one user, a
Session tab and an Admin tab, and the same corpus and 20 evaluation questions (`agg_cases_v1`), so the results
can be compared with jura_bot.

> **Not legal advice.** Answers are AI-generated and can be wrong. The case notes are fictitious; only the AGG
> text is real.

## For non-developers (short version)

1. Get an API key at [openrouter.ai](https://openrouter.ai/keys) and add a few dollars of credit.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and download this repository.
3. Copy `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
4. Run `uv run streamlit run main.py`; the app opens in your browser.
5. In the **Session** tab, describe a case (or drop a TXT/PDF file), click *Find similar cases and laws*,
   then *Assess the case*; change models and see costs in the **Admin** tab.

**Privacy and cost:** case texts and document passages go to the AI provider through OpenRouter; with
pseudonymization on (the default), names, addresses and similar data are replaced first. Sessions are saved
with the original text in the local `sessions/` folder. *Add a law* downloads from gesetze-im-internet.de, the
only other site the app contacts. An assessment usually costs less than a cent. The full
[user guide](https://farevalon.github.io/jura_bot_compact/user-guide/) explains every screen.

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
| Knowledge base | official German AGG (one page per §) + 100 English case notes from jura_bot: 101 documents, 343 pages, one multilingual index; add case notes (TXT/PDF) and German federal laws from gesetze-im-internet.de, embedded incrementally |
| Case matching | similar cases (case, question, assessment, date, similarity %) and relevant laws (§, title, citation, similarity %); semantic (cosine) or keyword (BM25) search; click a row to read it |
| RAG | per-page chunking with legal separators; query translation (multi-query, DE↔EN, step-back); `doc_type`/`language` filters; dense + BM25 search fused with RRF; switchable strategy |
| Tools | `search_legal_documents`, `calculate_deadline` (§ 15 (4) / § 21 (5) AGG, § 193 BGB), `calculate_compensation_frame` (§ 15 (2) AGG), `list_documents` |
| Security | input/upload validation, prompt-injection detection, passages as data, system-prompt canary, rate limit, optional pseudonymization |
| Design | compact, rounded layout for phones and desktops; colour themes in the sidebar: rainbow, orange, berry, light green, non-binary |
| UI | sessions saved as JSON (sidebar list, reopen, delete), assessment and follow-up questions with live progress, tool-call steps, RAG visualisation, charts, sources, export (JSON/CSV/Markdown/PDF), help |
| Admin | 5 chat models from different vendors, 2 embedding models, uploads and removal of added documents, document preview (page by page), usage and cost |
| Evaluation | jura_bot's 20 questions (English or German): retrieval A/B test (hit@1/5/10, MRR) and an LLM judge (outcome accuracy, reference coverage, cited §) |

## Structure

```text
main.py                  Streamlit entry point (Session and Admin tabs, sessions sidebar)
prompts/                 system, query-translation and judge prompts
knowledge/               agg.txt + c001–c100.txt + manifest.json (document types)
evaluation/              jura_bot's 20 questions (questions_en.json, questions_de.json)
sessions/                saved sessions as JSON (gitignored; knowledge/uploads/ holds added documents)
src/jura_bot_compact/
  core/                  config, LLM/embedding factory, prompts, usage tracking
  data/                  German federal laws from gesetze-im-internet.de
  retrieval/             knowledge base, hybrid search
  assessment/            case-note parser, case and law matching, saved sessions
  evaluation/            retrieval metrics, LLM-as-judge answer evaluation
  chat/                  tools, tool-calling loop, safety checks
  privacy/               pseudonymizer
  ui/                    message and match-table rendering, export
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

[MIT](LICENSE). The case notes in `knowledge/` and the questions in `evaluation/` are synthetic data from
jura_bot, licensed [EUPL-1.2](LICENSES/EUPL-1.2.txt) ("The jura_bot contributors"). `knowledge/agg.txt` is the
official AGG text, an official work without copyright (§ 5 (1) UrhG,
[LicenseRef-amtliches-Werk](LICENSES/LicenseRef-amtliches-Werk.txt)); so are the federal laws the app downloads
from gesetze-im-internet.de. `REUSE.toml` records the licence of every
file. To cite the project, use
[CITATION.cff](CITATION.cff) (GitHub's *Cite this repository* button).
