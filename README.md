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
citations. Besides the AGG, the app ships nine related laws (BGB, ArbGG, SBGG, StGB, StPO, VwGO, VwVfG,
SchulG NRW, LADG NRW); you choose in Settings which are in the knowledge base (by default the ArbGG, SBGG and
LADG NRW, so the app starts fast). You can add your own case notes and further German federal laws.

It is the compact course-project version of [jura_bot](https://github.com/farevalon/jura_bot): one user, a
session view and a Settings view (opened from the sidebar), and the same corpus and 20 evaluation questions
(`agg_cases_v1`), so the results can be compared with jura_bot.

## TL;DR

- **What:** a research assistant on German anti-discrimination law (AGG) for the **counsellors of
  anti-discrimination offices**. It finds similar cases and AGG sections, assesses the case with cited sources,
  computes deadlines and the compensation frame, and writes a report. The counsellor checks and decides.
- **Public use:** possible, but only as an **initial assessment**, with a disclaimer (AI-generated, not legal
  advice) and a referral to an anti-discrimination office or a lawyer.
- **How:** LangChain + OpenRouter (Claude Haiku 5.5 by default), advanced RAG (query translation, filters, hybrid
  search with RRF), four tools in a capped loop, security layers, Streamlit, deployed on Render.
- **Measured:** a frozen baseline (E1–E5). Retrieval raises legal correctness over No RAG (0.57) by
  0.14–0.16 with keyword and vector search (significant) and 0.12 with hybrid (not significant); the gold page
  is among the first five in 90% of the questions (jura_bot: 20%). A legal expert rated 30 answers at 0.95, the
  same level as the LLM judge (0.94), but the judge cannot rank answers like the expert (kappa ≈ 0):
  [baseline reference](docs/baseline.md).
- **See it:** the [presentation](https://farevalon.github.io/jura_bot_compact/presentation/) (16 interactive
  slides, also in `docs/presentation/`), the [user guide](docs/user-guide.md) and the
  [docs site](https://farevalon.github.io/jura_bot_compact/).

> **Not legal advice.** Answers are AI-generated and can be wrong. The case notes are fictitious; only the law
> texts are real.

## For non-developers (short version)

1. Get an API key at [openrouter.ai](https://openrouter.ai/keys) and add a few dollars of credit.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and download this repository.
3. Copy `.env.example` to `.env` and paste your key after `OPENROUTER_API_KEY=`.
4. Run `uv run streamlit run main.py`; the app opens in your browser.
5. Describe a case (or drop a TXT/PDF file), click *Find similar cases and laws*, then *Assess the case*
   and rate the answer with the stars; change models, choose the laws and see costs with the **Settings**
   button in the sidebar.

**Privacy and cost:** case texts and document passages go to the AI provider through OpenRouter **as you type
them**: this version does not mask names, so leave out names and other personal data. Sessions are saved with
the original text in the local `sessions/` folder. *Add a law* downloads from gesetze-im-internet.de, the only
other site the app contacts. An assessment usually costs less than a cent; the first start embeds the default
knowledge base once (about a tenth of the 1.5 minutes and $0.025 that all laws take). The full
[user guide](https://farevalon.github.io/jura_bot_compact/user-guide/) explains every screen.

## Quick start (developers)

```bash
uv sync                          # Python 3.12, dependencies, dev tools
cp .env.example .env             # set OPENROUTER_API_KEY
uv run streamlit run main.py
uv run python -m pytest          # tests: no network, no key
uv run pre-commit run --all-files
uv run --group eval python -m pytest tests/evals --evals   # LLM evaluation (DeepEval, RAGAS): costs money
```

Deploy on [Render](https://render.com) with the included `render.yaml` blueprint (see
[Setup and deployment](https://farevalon.github.io/jura_bot_compact/setup/)).

## Features

| Area | What |
|---|---|
| Knowledge base | official German AGG (one page per §) + 100 English case notes from jura_bot (101 documents, 343 pages), plus nine related laws in `knowledge/laws/` (ArbGG, BGB, SBGG, StGB, StPO, VwGO, VwVfG, SchulG NRW, LADG NRW), each switched on or off in Settings: by default ArbGG, SBGG and LADG NRW (1,229 chunks), all laws about 11,800 chunks; one multilingual index; embeddings cached on disk per model; add case notes (TXT/PDF) and German federal laws from gesetze-im-internet.de, embedded incrementally |
| Case matching | similar cases (case, question, assessment, date, similarity %) and relevant laws (§, title, citation, similarity %); semantic (cosine) or keyword (BM25) search; click a row to read it |
| RAG | per-page chunking with legal separators; query translation (multi-query, DE↔EN, step-back); `doc_type`/`language` filters; dense + BM25 search fused with RRF; switchable strategy (hybrid, vector, keyword or *No RAG*: the model answers from its own knowledge); three system prompts (full rules, structured with tone and guardrails, minimal), viewable in Settings with a prompt-engineering checklist |
| Tools | `search_legal_documents`, `calculate_deadline` (§ 15 (4) / § 21 (5) AGG, § 193 BGB), `calculate_compensation_frame` (§ 15 (2) AGG), `list_documents` |
| Security | input/upload validation, prompt-injection detection, passages as data, system-prompt canary, rate limit, guardrails against speculation about protected characteristics (pseudonymization is not offered in this version) |
| Design | compact, rounded layout for phones and desktops; colour themes in the sidebar: rainbow, orange, berry, light green, non-binary |
| UI | English or German (interface and answers), light or dark; question box with a model selector and **+** to attach a document; three random examples from a pool of 15; sessions saved as JSON (searchable sidebar list that can be collapsed, reopen, delete); a Library (laws, cases, reports, sessions); assessment and follow-up questions with live progress and three suggested follow-ups; tool-call steps, RAG visualisation, charts, sources; copy buttons; a report as PDF, Markdown or Word; 1–5 star rating per answer; export (JSON/CSV/Markdown/PDF); help and About |
| Settings | *Settings* button in the sidebar: 5 chat models from different vendors, 2 embedding models, retrieval and system prompt (with a prompt viewer); the laws in the knowledge base, uploads, removal of added documents and document preview (page by page); usage and cost; your ratings by setting |
| Evaluation | on jura_bot's corpus and 20 questions (English or German): retrieval (hit@1/5/10, MRR); RAG keyword vs vector vs hybrid vs no RAG, graded by an LLM judge (outcome accuracy, reference coverage, cited §); system prompt behaviour checks (secrecy, domain, discrimination, injection, result line); your own star ratings compared with the judge. A **baseline** of five experiments (system prompt, retrieval, model with tool calling, embedding model, chunking; paired bootstrap differences, re-runs checked for non-inferiority), frozen complete in `evaluation/baselines/` and viewable in *Developer → Evaluations → Baseline & re-runs*; an **expert evaluation** with the baseline parameters (30 case notes of the knowledge base and 30 baseline answers, Likert; in the app or as an Excel workbook) compared with the judge and the checks; and a **production** tier: checks on every answer, judged checks within a daily budget, feedback that becomes test questions after review (opt-in), a smoke test per new configuration |

## Structure

```text
main.py                  Streamlit entry point (session, Library and Settings views, sidebar, top bar)
prompts/                 system (full rules), system_structured, system_minimal, system_no_rag,
                         query-translation, judge, behaviour_judge, followups and answer_language prompts
knowledge/               agg.txt + c001–c100.txt + manifest.json (jura_bot's corpus, document types)
  laws/                  nine more laws (federal and NRW) + manifest.json, written by scripts/fetch_laws.py
evaluation/              jura_bot's 20 questions (questions_en.json, questions_de.json), prompt_checks.json
  baselines/             the frozen baseline E1–E5 (answers, judge scores and reasons) and the expert ratings
scripts/expert_workbooks.py  the expert evaluation as an Excel workbook (export / import)
scripts/fetch_laws.py    downloads the laws in knowledge/laws/
sessions/                saved sessions as JSON (gitignored; knowledge/uploads/ holds added documents)
data/embeddings/         embedding cache, one file per embedding model (gitignored)
src/jura_bot_compact/
  core/                  config, LLM/embedding factory, prompts, usage tracking
  data/                  German federal laws (gesetze-im-internet.de), NRW laws (recht.nrw.de)
  retrieval/             knowledge base, embedding cache, hybrid search
  assessment/            case-note parser, case and law matching, saved sessions
  evaluation/            retrieval metrics, LLM-as-judge, prompt behaviour checks, human ratings, answer-quality
                         rubric, baseline experiments, production monitor, feedback goldens, smoke test
  chat/                  tools, tool-calling loop, follow-up suggestions, safety checks
  privacy/               pseudonymizer (not used in this version)
  ui/                    rendering, English/German texts, examples, report (PDF/Markdown/Word), copy
                         button, colour themes and light/dark, export
tests/                   pytest + AppTest with fake models (230 tests); evals/: DeepEval + RAGAS
docs/                    MkDocs site (GitHub Pages, Read the Docs theme)
```

## Documentation

**<https://farevalon.github.io/jura_bot_compact/>**: [user guide](docs/user-guide.md),
[setup and deployment](docs/setup.md), [architecture](docs/architecture.md) (RAG, tool calling, security,
limitations, improvements), [security limitations](docs/security.md), [development](docs/development.md),
[requirements map](docs/requirements.md), [baseline reference](docs/baseline.md), [evaluation options](docs/evaluation-options.md), [presentation](https://farevalon.github.io/jura_bot_compact/presentation/), [pending work](docs/pending.md), [future features](docs/future-features.md), [best practices](docs/best-practices.md) (reusable in other LLM projects),
API reference and [changelog](CHANGELOG.md).

## Contributors

- [farevalon](https://github.com/farevalon), with Claude Code

## License

[MIT](LICENSE). The case notes in `knowledge/` and the questions in `evaluation/` are synthetic data from
jura_bot, licensed [EUPL-1.2](LICENSES/EUPL-1.2.txt) ("The jura_bot contributors"). `knowledge/agg.txt` is the
official AGG text, an official work without copyright (§ 5 (1) UrhG,
[LicenseRef-amtliches-Werk](LICENSES/LicenseRef-amtliches-Werk.txt)); so are the laws in `knowledge/laws/` and
the federal laws the app downloads from gesetze-im-internet.de. `REUSE.toml` records the licence of every
file. To cite the project, use
[CITATION.cff](CITATION.cff) (GitHub's *Cite this repository* button).
