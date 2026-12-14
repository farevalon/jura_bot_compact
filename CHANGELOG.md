# Changelog

All notable changes to this project are documented here, in the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, newest first.

## [Unreleased]

### Focus on anti-discrimination law (AGG), cloud-first ([#2](https://github.com/farevalon/jura_bot_compact/pull/2), not merged yet)

#### Added

- Knowledge base = jura_bot's `agg_cases_v1` corpus, so results can be compared with jura_bot: the official
  German AGG (`knowledge/agg.txt`, one page per §) and 100 English case notes (`c001`–`c100`); 101 documents,
  343 pages. One multilingual index; query translation adds a German variant for the statute.
- jura_bot's 20 evaluation questions in English and German (`evaluation/questions_*.json`).
- `evaluation/` package: retrieval metrics as in jura_bot (hit@1/5/10, MRR, recall@10) and an LLM-as-judge
  answer evaluation (`prompts/judge.md`; outcome accuracy, reference coverage, norm and key-fact recall,
  injection check), both in the Admin tab with a question-language switch and CSV download.
- Tool `calculate_compensation_frame` (§ 15 (2) AGG, with the three-salary cap for non-hiring) and its chart.
- AGG-specific system prompt (assessment structure §§ 1–3, 22, justification, claims and time limits, a final
  `Result:` line), query-translation prompt and chat suggestions.
- Pseudonymizer labels for case notes ("Person seeking advice", "Other party", German role labels).
- `docs/examples/injection_complaint.txt` to try the prompt-injection defences by upload.

#### Changed

- Knowledge-base build embeds in batches of 128 chunks and builds the BM25 index once (was one request and
  one index rebuild per document); long § titles are carried into continuation chunks.
- `retrieval/evaluation.py` moved to `evaluation/retrieval.py`; the test corpus is built once per test run.
- Licensing: cases and questions EUPL-1.2 (jura_bot), `agg.txt` `LicenseRef-amtliches-Werk`.

#### Fixed

- The pseudonymizer masked ISO dates (e.g. `2026-03-02`) as phone numbers, hiding them from the deadline tool;
  phone numbers must now start with `+` or `0`.

#### Removed

- The `legal_qa_v1` documents (small-animal statute, judgment, lease, guideline, circular) and the
  default-interest tool (§ 288 BGB), which do not fit the AGG domain.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no real API calls were made; all tests use fake
models). Coding-assistant tokens (Claude Code) are not included.

### Compact legal RAG assistant ([#1](https://github.com/farevalon/jura_bot_compact/pull/1), merged 2026-12-14)

#### Added

- Streamlit app (`main.py`) with a Chat tab and an Admin tab.
- Knowledge base from the synthetic `legal_qa_v1` dataset of [jura_bot](https://github.com/farevalon/jura_bot):
  per-page chunking with legal separators, OpenRouter embeddings, BM25 index, uploads (TXT/PDF ≤ 5 MB), and
  automatic rebuild when files change.
- Retrieval: query translation (multi-query, other language, step-back), metadata filters, hybrid search with
  Reciprocal Rank Fusion, switchable strategies and a retrieval evaluation (hit rate, MRR, recall).
- Tool calling with four tools: document search, deadline calculator, default-interest calculator,
  document list; capped loop with error handling.
- Security: input and upload validation, prompt-injection detection, passages tagged as data, system-prompt
  canary, app-wide rate limit, optional rule-based pseudonymization.
- Multi-model selection (5 vendors), token and cost tracking, conversation export (JSON, CSV, Markdown, PDF).
- Tests (39, no network, 96 % coverage of non-UI code), ruff, pre-commit, CI (`lint`, `test` on Ubuntu and
  Windows, `docs`), MkDocs site on GitHub Pages, Render blueprint.
- README badges; REUSE compliance (`REUSE.toml`, `LICENSES/`), `CITATION.cff`, and `reuse` and Conventional
  Commits hooks.

#### Removed

- Unused dependencies `matplotlib`, `plotly` and `python-docx`.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no real API calls were made; all tests use fake
models). Coding-assistant tokens (Claude Code) are not included.
