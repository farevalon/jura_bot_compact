# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Jura Bot Compact: a single-user Streamlit research assistant for German anti-discrimination law (AGG), a course
project and the compact version of
[jura_bot](https://github.com/farevalon/jura_bot). LangChain + OpenRouter (OpenAI-compatible `ChatOpenAI`),
advanced RAG, four tools; rule-based pseudonymization exists but is not offered in this version. Deployed on Render via `render.yaml`.
Keep it simple: no multi-user features, one session view (case → similar cases and laws → assessment →
follow-ups with three suggestions, star ratings, copy buttons, report as PDF/Markdown/Word), a Library view
(`ss.view == "library"`: laws, cases, reports, sessions), one Settings view (sidebar *Settings* button,
`ss.view == "settings"`, English only), a sidebar (new session, library, search, collapsible sessions, colour
theme, About, Settings) and a top bar (EN/DE, light/dark, GitHub).

## Commands

```bash
uv sync                                     # app + dev tools
uv run streamlit run main.py                # the app (needs OPENROUTER_API_KEY in .env)
uv run python -m pytest                     # all tests; no network or key needed
uv run python -m pytest tests/test_chat.py::test_agent_stops_after_max_steps   # a single test
uv run python -m pytest --cov --cov-report=term-missing
uv run pre-commit run --all-files           # exactly what CI's lint job runs (plus pytest)
uvx --with-requirements docs/requirements.txt mkdocs build --strict           # docs site
uv run python scripts/fetch_laws.py         # re-download knowledge/laws/ (network; check the NRW URLs)
uv run python scripts/warm_cache.py         # fill data/embeddings/ (Render's build step; --all for every law)
uv run python scripts/expert_workbooks.py export   # the expert evaluation as Excel (.temp/expert-review/; `import FILE` reads it back)
uv run python scripts/rejudge.py --freeze       # re-judge the saved E1 answers after a judge-prompt change (API cost)
uv run --group eval python -m pytest tests/evals --evals   # LLM evaluation (DeepEval, RAGAS): real API calls, costs money
uv run --group eval python -m pytest tests/evals/test_answer_quality.py --evals --freeze-baseline   # one experiment (E1)
```

CI jobs (`.github/workflows/ci.yml`) must keep these names: `lint`, `test (ubuntu-latest)`,
`test (windows-latest)`, `docs`. `pages.yml` publishes the docs to GitHub Pages.

## Architecture

`main.py` wires the UI only; logic is in `src/jura_bot_compact/`:

- `core/config.py`: every setting (models, chunking, limits such as `MAX_CASE_CHARS`, `MATCHES_SHOWN`,
  `MAX_CONTEXT_PASSAGES`, `RATE_LIMIT`, paths incl. `SESSION_DIR`, `LAWS_DIR`, `EMBEDDING_CACHE_DIR`),
  `STRATEGIES` (incl. `"none"` = No RAG), `SYSTEM_PROMPTS`, `NO_RAG_PROMPT`, `DEFAULT_LAWS` (laws on by
  default: ArbGG, SBGG, LADG NRW); `Settings.rag`/`Settings.prompt`; `Settings.pseudonymize` defaults to False.
  `ROOT` is the repo root.
- `core/llm.py`: the only factories, `get_chat_model` and `get_embeddings` (custom `OpenRouterEmbeddings`
  via `requests` so usage/cost is recorded). Tests monkeypatch these two module attributes.
- `retrieval/knowledge_base.py`: pages (`<!-- page -->` in TXT) → per-page chunks with metadata
  `source/page/doc_type/language` → float32 NumPy vectors + BM25. Doc types come from `manifest.json` in each
  folder: `shipped_folders()` = `knowledge/` + `knowledge/laws/`, `default_folders()` adds `knowledge/uploads/`
  (gitignored). `fingerprint()` of the shipped folders drives full rebuilds; added cases and laws go in
  incrementally with `add_files` (only the new file is embedded) and out with `remove_upload` +
  `KnowledgeBase.remove`. Section headings are `§ n` or `Art. n` lines, with or without a title.
  Statutes are never pseudonymized. `KnowledgeBase.subset(corpus_names())` = jura_bot's corpus only.
  Law selection: `law_files()` lists the switchable statutes (`knowledge/laws/` + uploads, not the AGG);
  `build_knowledge_base(skip=frozenset(...))` leaves files out; `KnowledgeBase.law_names()` gives each
  statute's abbreviation (`matching.law_abbreviations` calls it).
  `retrieval/embedding_cache.py`: `EmbeddingCache` in `data/embeddings/<model>.npz` (gitignored), keyed by
  SHA-256 of the chunk text; passed as `cache=` to `build_knowledge_base`/`add_files`, so switching a law on
  embeds that law only. 1,229 chunks by default, ~11,800 with all laws.
  `retrieval/vector_store.py`: `ChromaStore` (the default; Settings → Knowledge base → *Vector store*,
  `Settings.vector_store` = `chroma` | `numpy`; `warm_cache.py` fills it; the evaluations use NumPy): vectors in `data/chroma/` (gitignored), `KnowledgeBase.store`;
  with a store `kb.vectors` is empty, so use `kb.dense_ranking`/`kb.similarities`, never `kb.vectors`, outside
  `knowledge_base.py`. Tests point `config.CHROMA_DIR` at `tmp_path`.
- `retrieval/search.py`: query translation → filters → dense and/or BM25 per variant → RRF; returns a
  `SearchTrace` that the UI visualises.
- `chat/tools.py`: tools built per question around a `ToolContext`; they return text for the model and append
  structured data to `ctx.steps` (rendered by `ui/views.py`). `ui/themes.py`: the sidebar colour themes, a
  stylesheet that only targets keyed elements (`jb_banner`, `jb_primary_*`, `jbcard_*`); keep those keys. Citations are numbered across searches in
  `ctx.sources` (`ToolContext.cite`).
- UI texts: `ui/i18n.py` (`TEXTS["en"|"de"]`, same keys and placeholders, tested); `main.py` builds the top bar
  first and uses `T = partial(t, language=lang)` everywhere below. Answers get the language through
  `run_agent(language=...)` (`prompts/answer_language.md`); the evaluations pass none. `ui/examples.py`: 15
  bilingual examples, 3 picked per session (`ss.example_picks`); a picked one is set as the chat input's draft
  (`ss.case_input = text`). `chat/followups.py` + `prompts/followups.md`: 3 suggestions per answer
  (`msg["followups"]`, a side task that may fail). `ui/report.py`: one Markdown report rendered to PDF and Word
  (`python-docx`). `ui/clipboard.py`: copy button as an inline CCv2 component. Dark mode: `themes.appearance_css`
  (a CSS invert filter; Streamlit's theme can't be switched from the script).
- Logging: `core/logs.py` writes JSON lines to `logs/app.jsonl` (`log_event(log, "event", **fields)`; the
  session and answer ids come from context variables set in `main.py`). Fields are ids, counts, timings only.
- Developer mode: `core/diagnostics.py` (parameters, per-session tool log, structured log reader, runs in
  `config.EVAL_RESULTS_DIR`) rendered by `ui/devtools.py` (tabs Live, Parameters, Tool log, App log,
  Evaluations; each renders only while open, `on_change="rerun"`) in
  Settings → *Developer*; its toggle `dev_mode` adds the `developer_button` (top bar) that opens the same panel
  as a right-side drawer. English only, like Settings.
  Live tab: `ui/live_dashboard.py` on `core/live.py` (in-memory `FEED` fed by a logging handler and
  `live.emit`; answers show a live trace via `FEED.watch` and keep it in `msg["trace"]`; the tab refreshes with
  `st.fragment(run_every=...)`; pytest evaluation runs write progress to `evaluation/results/live/` through
  `run_parallel` → `live.task_done` and the `live_progress` fixture). New events: `llm_start`, `tool_start`
  (feed only), `evaluation_queued`, `evaluation_done` (logged).
- `chat/agent.py`: manual tool-calling loop (`bind_tools`, `ToolMessage`), capped at `MAX_TOOL_STEPS`;
  `run_agent(context=...)` adds pre-matched chunks as numbered passages to the question; `rag=False` (No RAG)
  keeps only the two calculators and uses `prompts/system_no_rag.md`. `laws_in(ctx)` fills the prompts'
  `{laws}` placeholder from `kb.law_names()` (prompts without it ignore it).
- `assessment/cases.py`: parses case notes (jura_bot's Facts / Legal assessment / Result; otherwise first line =
  title, last date = date). `assessment/matching.py`: per-chunk similarity (semantic cosine or keyword BM25 scaled
  to the best), best chunk per case note / per statute section, law labels from each law's header abbreviation,
  and `context_chunks` for the assessment. `assessment/sessions.py`: sessions as JSON in `sessions/` (gitignored,
  original text).
- `data/federal_laws.py`: searches gesetze-im-internet.de's table of contents, downloads a law's XML zip and
  writes it in the `agg.txt` format (`Law.source` → "Quelle:" line); the app's only network access besides
  OpenRouter. `data/nrw_laws.py` parses recht.nrw.de HTML into a `Law`; used only by `scripts/fetch_laws.py`.
  Tests use fake HTTP.
- `chat/safety.py`: validation, injection patterns, `<passage>` wrapping, canary leak check, `RateLimiter`.
- `privacy/pseudonymizer.py`: not offered in this version (no setting in the UI); `main.py` sets
  `pseudonymizer = None`, so `mask()`/`unmask()` pass text through and case texts reach the provider unmasked.
  The module and its tests are kept for a later version. Sessions keep the original text.
- `main.load_knowledge_base(embedding_model, files, excluded, _tracker)`: `st.cache_resource(max_entries=1)`,
  only one knowledge base in memory; `excluded` = `st.session_state.excluded_laws` (initialised from
  `DEFAULT_LAWS`; the *Laws* form in Settings → *Knowledge base* changes it).

- `evaluation/`: `retrieval.py` (hit@1/5/10, MRR per strategy), `judge.py` (LLM judge + string checks;
  `compare_answers`/`summarize_by` for the RAG and prompt comparisons; `run_parallel` runs answers
  `EVAL_WORKERS` at a time, so answer functions must not call Streamlit), `behaviour.py` (system prompt checks
  from `evaluation/prompt_checks.json`: judge verdict AND code word checks) and `human.py` (star ratings from
  sessions, agreement with the judge), on jura_bot's 20 questions in `evaluation/questions_{en,de}.json`.
  This project's sets (drafts, `"status": "draft"`, need a legal review): `questions_de_native.json`,
  `scope_cases.json`, more attacks in `adversarial_cases.json`, `conversations.json`; tags for breakdowns in
  `question_tags.json` (jura_bot's questions and synthetic goldens) or inline; loaders, `question_tags()` and
  `dataset_version()` in `evaluation/__init__.py`.
  Every evaluation runs on `kb.subset(corpus_names())`, never on the laws or uploads.
  `harness.py`: the pipeline without Streamlit (`answer_question` -> `Sample` with the retrieved passages and
  the tool calls with their arguments; `callbacks=` reaches every model and tool call, for tracing);
  `tool_checks.py`: deterministic tool selection and parameter accuracy, rules from the question text.
  `tests/evals/` (run with `deepeval test run ... --evals`): `test_agent.py` (tool checks + RAGAS
  `DiscreteMetric` judge), `test_regression.py` and `test_rag.py` (traced with DeepEval's LangChain
  `CallbackHandler`; goldens in `tests/evals/.dataset.json` and `synthetic_dataset.json`), `test_rag_ragas.py`,
  `test_adversarial.py` (adversarial and scope cases), `test_multi_turn.py` (scripted conversations); metrics in
  `tests/evals/metrics.py`, thresholds in `evaluation/thresholds.py`. Collected only with `--evals` (`tests/conftest.py`), need `uv sync --group eval`,
  run every call through `core.llm` (adapters in `tests/evals/conftest.py`), keep telemetry off, upload nothing
  to Confident AI; `-p no:deepeval` in `pyproject.toml` must stay; on Windows set `PYTHONUTF8=1`.
  All judges use `harness.judge_settings`: DeepSeek V4.1 Flash (the default chat model is Claude Haiku 5.5 since
  OpenAI blocked the account), or Gemini 3.1 Flash Lite when DeepSeek is the chat model (E3's DeepSeek row and its
  second judge); reasoning off where
  `config.REASONING_SWITCH_MODELS` allows it (reasoning tokens count against `max_tokens`).
- Two-tier evaluation (docs/evaluation-report.md section 11). **Baseline** experiments, one factor each, paired
  on the same cases, rows carry `condition` and `repeat`: E1 `test_answer_quality.py` (system prompt;
  `evaluation/rubric.py` = six-criteria judge `prompts/answer_quality_judge.md` + guardrail/ground/§ checks;
  cases in `evaluation/rubric_cases.py`, part of `dataset_version()`), E2 `test_rag_session.py` (strategy;
  RAGAS + DeepEval + GEval on the same answers), E3 `test_model_comparison.py` (model; `labelled_checks` vs
  `evaluation/agent_expectations.json`), E4/E5 `test_retrieval_variants.py` (embedding model, chunking from
  `config.CHUNKINGS`; retrieval stage first, `--with-answers` for stage 2). The `experiment` fixture in
  `tests/evals/conftest.py` saves the run with judge/factor/repeats; `--freeze-baseline` / `--compare-baseline`
  use `evaluation/baseline.py`; stats in `core/diagnostics.py` (`paired_delta`, `non_inferiority`,
  `run_table`, `ablation_table`, `agreement`). Frozen baselines are committed complete (answers, judge
  reasons; `config.PUBLISH_TEXTS`) in `evaluation/baselines/` (`config.BASELINE_DIR`, `baseline.publish` on every
  freeze, `baseline.run_path` = local run or the committed copy; reference values in
  `docs/baseline.md`); tests redirect `BASELINE_DIR` to a temporary folder. **Production** (`evaluation/production.py`, called from
  `main.py`): `monitor.free_checks` on every answer, judged checks in a background `POOL` (sampled, daily
  budget; `prompts/grounding_judge.md`), feedback form → `feedback.candidate` (opt-in) → review queue →
  `evaluation/production/goldens.json` (gitignored, user text), smoke test per configuration fingerprint
  (`evaluation/smoke.py`, `config.SMOKE_CASES`). Monitor files hold scores only (`config.MONITOR_DIR`). Tests:
  the autouse `production_sandbox` fixture in `tests/conftest.py` redirects these folders and replaces `POOL`.
  Views: `ui/evaluation_panel.py` (Baseline & re-runs, Production monitor), opened from `ui/devtools.py`.
  Human evaluation (`evaluation/survey.py`): the judge's six criteria + trust + sources as labelled 5-point
  Likert statements (texts `sv_*` in `ui/i18n.py`); baseline expert evaluation, Likert only, with the
  baseline parameters: *Expert: knowledge base* (`ui/knowledge_review.py`, 30 of the 100 case notes,
  `config.KB_SAMPLE`, `survey.KB_ITEMS`) and *Expert: chatbot* (`ui/human_review.py`, the answers to 30 test cases
  of the frozen E1 run in `config.HUMAN_CONDITION`, `survey.EXPERT_ITEMS`); results in `evaluation/results/human/`,
  *Freeze* writes the summaries to `evaluation/baselines/human_*.json` and the raw ratings to
  `evaluation/baselines/human/*.jsonl` (`survey.publish_ratings`, pseudonyms as entered); the same as a two-tab Excel workbook
  (`scripts/expert_workbooks.py`); in *Baseline & re-runs* the ratings join E1's rows as `expert:*` metrics
  (`survey.with_expert`, `expert_comparison`; local reviews or the committed copy, `survey.expert_reviews`;
  *Baseline & re-runs* lists the local runs and the committed baseline runs, so the deployed app shows them); production: stars, then one
  rotating statement (`survey.rotating_item`) and reasons under each answer, a session check
  (`session_check`, UMUX-Lite in ~1 of 5 sessions); monitor kinds `survey` / `survey_session`
  (`monitor.session_surveys`); scores and fixed labels only.
- Settings view in `main.py`: sections *Model and prompt* (name kept; it holds model, retrieval and the
  system prompt), *Knowledge base* (laws form `laws_form` first), *Usage and ratings*, *Evaluation*, *Developer*; its widgets
  use `persist_state="session"` so they keep values while hidden. `render_prompt` is the prompt viewer
  (rendered/source, and a checklist from `core.prompts.prompt_profile`/`PRACTICES`, a keyword check).

Prompts are in `prompts/*.md` (`---HUMAN---` splits system/human): `system` (full rules, the default),
`system_structured` (Markdown sections, tone, workflow with self-check, output format, guardrails),
`system_minimal` (baseline without the safety rules), `system_no_rag`, `query_translation`, `judge`,
`behaviour_judge`, `answer_quality_judge`, `grounding_judge`, `followups`, `answer_language`. `system` and `system_structured` take `{laws}`, `{today}`, `{canary}`;
`tests/test_core.py` checks the placeholders of all of them.

Data: the top level of `knowledge/` is jura_bot's `agg_cases_v1` corpus, kept identical (101 documents, 343
pages: German `agg.txt` + English `c001`–`c100`) so results compare with jura_bot; don't add documents there
(use uploads or `docs/examples/`). Further laws go to `knowledge/laws/` through `scripts/fetch_laws.py`
(federal: gesetze-im-internet.de; NRW: recht.nrw.de, whose URLs contain the version date). The questions must never go into the knowledge base. `.temp/` (gitignored) is a local copy
of jura_bot's data.

## Conventions

- Commits follow Conventional Commits (`feat(scope): subject`), enforced by the `commit-msg` hook; every file
  needs licence info via `REUSE.toml` (`reuse lint` hook): code MIT, `knowledge/` and
  `evaluation/` EUPL-1.2 (from jura_bot), `knowledge/agg.txt` and `knowledge/laws/**`
  `LicenseRef-amtliches-Werk`, `evaluation/prompt_checks.json` MIT.
- Tests use `FakeEmbeddings` and `FakeToolModel` from `tests/conftest.py`; never call the network in tests.
- Logs contain ids, counts and timings, never question, answer or document text. Evaluation reports
  (`evaluation/results/`, gitignored) may hold the judges' reasons, which quote answers to the evaluation
  questions (`EVAL_SAVE_REASONS=0` drops them); pass thresholds live in `evaluation/thresholds.py`.
- `docs/presentation/index.html`: the project presentation (16 slides, one self-contained HTML file with
  images in `docs/presentation/images/`; MkDocs copies it to the site as `/presentation/`). Its numbers come
  from the frozen baseline: update them with a new baseline. The two photos carry their own licences in
  `REUSE.toml` (CC-BY-4.0, LAL-1.3); the app screenshots show only example cases, never a user's session.
- `docs/security.md` lists the known security gaps of a public deployment (no login, no spending cap, ...);
  update it when one is fixed or a new one appears.
- Open tasks live in `docs/pending.md`, each linked to a GitHub issue (move done items to the CHANGELOG, close
  the issue); planned features (anonymization, voice chat, authentication, graph RAG, CAG/KAG/neuro-symbolic RAG, MCP) in `docs/future-features.md`.
- Keep `docs/` (user guide, architecture, requirements map) and the README in step with behaviour changes;
  `CHANGELOG.md` needs an LLM-usage line per PR.
- `.claude/skills/developing-with-streamlit` and `.agents/skills/...` are symlinks into the installed Streamlit;
  don't edit them. `setup_project.py` is the one-off bootstrap script, not part of the app.
