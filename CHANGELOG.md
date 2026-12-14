# Changelog

All notable changes to this project are documented here, in the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, newest first.

## [Unreleased]

### Colour themes and a compact design for phones ([#5](https://github.com/farevalon/jura_bot_compact/pull/5) into the feature branch, reaching `main` with [#6](https://github.com/farevalon/jura_bot_compact/pull/6), not merged yet)

#### Added

- *Colour theme* dropdown in the sidebar: rainbow, orange, berry, light green and non-binary (black and white
  with the flag's yellow and purple), kept in the URL (`ui/themes.py`).
- Descriptive `alt` texts for every table.

#### Changed

- Compact, rounded base design in `.streamlit/config.toml` (14 px text, large radii, pill buttons, tight
  padding); the header, the main buttons and the session sections are keyed cards the themes colour.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no real API calls were made; all tests use fake
models). Coding-assistant tokens (Claude Code) are not included.

### Case sessions: similar cases and laws, assessment, adding cases and laws ([#4](https://github.com/farevalon/jura_bot_compact/pull/4), merged 2026-12-14)

#### Added

- Sessions: a "New session" button and the saved sessions in the sidebar; each session is a JSON file in the
  gitignored `sessions/` folder (original text, this computer only), with export and delete.
- Case input by typing, pasting or dropping a TXT/PDF file (text extracted; up to 6,000 characters).
- Similar cases (case, question, assessment, date, similarity %) sortable by similarity or date, and relevant
  law sections (law, title, citation, similarity %), with a choice of semantic (embeddings) or keyword (BM25)
  search; click a row to read the case or the section (`assessment/matching.py`, `assessment/cases.py`).
- "Assess the case": the agent gets the matched sections and case notes as numbered passages, then answers
  follow-up questions.
- "Add cases": upload case notes (TXT/PDF), embedded into the running knowledge base without a rebuild.
- "Add a law": search a German federal law by name or abbreviation on gesetze-im-internet.de, confirm it, and it
  is downloaded, split into one page per § and embedded (`data/federal_laws.py`). Added documents can be removed
  in the Admin tab.
- Admin: *Preview a document* shows any knowledge document (`agg.txt`, the case notes, added files) page by
  page, with a download.

#### Changed

- The Chat tab is replaced by the Session tab; the Admin tab stays.
- The knowledge base can add and remove single documents (`add_files`, `KnowledgeBase.remove`); the cache is
  rebuilt only when a shipped file changes. Section headings also recognise articles ("Art. 3"), and law labels
  use each law's own abbreviation.
- `validate_question` takes a size limit; `ToolContext.cite` numbers passages for searches and given context.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no real API calls were made; all tests use fake
models and a fake HTTP server). Coding-assistant tokens (Claude Code) are not included.

### Keep tool results at the tool-step limit; live evaluation ([#3](https://github.com/farevalon/jura_bot_compact/pull/3), merged 2026-12-14)

#### Fixed

- When the model still asked for tools after the last allowed round, the final, tool-free call dropped all
  tool results, so the model answered without its passages ("no sources found"). The results now go along as
  text. Live evaluation: English outcome accuracy 0.55 → 0.75, citation rate 0.80 → 0.95.

**Live evaluation (2026-12-14):** `gpt-6-luna`, `text-embedding-3-small`, judge `claude-haiku-5.5`, hybrid
search with query translation, pseudonymization on; jura_bot's baseline in brackets (German questions).

| Questions | hit@1 | hit@5 | hit@10 | MRR | Outcome accuracy | Reference coverage | Mean score (0–5) |
|---|---|---|---|---|---|---|---|
| English | 0.65 | 1.00 | 1.00 | 0.817 | 0.75 | 0.69 | 3.4 |
| German | 0.70 (0.05) | 1.00 (0.20) | 1.00 (0.50) | 0.814 (0.157) | 0.60 (0.56) | 0.72 | 3.55 |

**OpenRouter usage:** 1,988 calls, 2,858,365 tokens (2,455,370 in / 402,995 out), $0.3270 (source: the app's
usage tracker in the evaluation runs: one full run of retrieval and answers in both languages, one answer-only
re-run after the fix, and two single-question debug runs, whose tokens are not included in the token count).
Coding-assistant tokens (Claude Code) are not included.

### Focus on anti-discrimination law (AGG), cloud-first ([#2](https://github.com/farevalon/jura_bot_compact/pull/2), merged 2026-12-14)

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
