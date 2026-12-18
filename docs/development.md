# Development

## Commands

```bash
uv sync                                         # install app + dev tools
uv run streamlit run main.py                    # run the app
uv run python -m pytest                         # all tests (no network, no API key)
uv run python -m pytest tests/test_chat.py::test_agent_stops_after_max_steps   # one test
uv run python -m pytest --cov --cov-report=term-missing                         # coverage
uv run ruff check --fix . && uv run ruff format .
uv run pre-commit install                       # pre-commit and commit-msg hooks
uv run pre-commit run --all-files               # the same checks CI runs
uv sync --group eval                            # DeepEval and RAGAS, for the LLM evaluation harness
uv run --group eval python -m pytest tests/evals --evals    # LLM evaluation: real API calls, costs money
```

## Tests

Tests never call the network. `tests/conftest.py` provides:

- `FakeEmbeddings`: deterministic bag-of-words hashing vectors, so texts that share words are similar;
- `FakeToolModel`: LangChain's `FakeMessagesListChatModel` with a `bind_tools` override, replaying scripted
  `AIMessage`s (including tool calls);
- `kb`: the real knowledge base from `knowledge/` (101 documents), embedded with the fakes. It is
  session-scoped, built once per test run, so tests must not modify it.

| File | Covers |
|---|---|
| `test_retrieval.py` | the corpus matches jura_bot (101 documents, 343 pages), chunking (incl. untitled § headings), metadata filters, language detection, RRF, hybrid/keyword search, query translation (and its failure), uploads, the embedding cache, `KnowledgeBase.subset`, leaving out excluded laws (`skip`, `law_files`), `KnowledgeBase.law_names`, statutes not pseudonymized, the English and German question sets match, retrieval evaluation |
| `test_evaluation.py` | judge prompt placeholders, parsing the judge's verdict (clamping, garbage), norm and key-fact string checks, summary, leaks and errors in a run, missing question file, comparison of configurations, behaviour checks, human ratings and agreement, the parallel runner, the evaluation harness (answers with their retrieved passages, the corpus with the cache, reports without texts), `tests/evals/` left out without `--evals` |
| `test_chat.py` | each tool and its validation (AGG deadlines, compensation cap), the injection example being flagged, the agent loop (tool use, unknown tool, tool error, step cap, prompt leak), no-RAG tools and prompt, the chosen system prompt, `{laws}` filled with the laws in the knowledge base, safety checks, rate limiter |
| `test_core.py` | placeholders of every prompt (incl. `system_structured`), `prompt_profile` finding the practices, `Settings.prompt`, LLM and embedding factories, missing key, usage tracking, pseudonymization (the module is kept, though the app does not use it now; including the case-note labels), exports |
| `test_assessment.py` | case-note parsing (shipped and free-form, date formats), semantic and keyword matching, query-translation variants, sorting, context passages for the assessment, sessions (round trip, safe ids), adding and removing documents |
| `test_federal_laws.py` | gesetze-im-internet.de with fake HTTP: table of contents (official links only), law search, XML to knowledge-base text, download, rejected input |
| `test_nrw_laws.py` | recht.nrw.de with fake HTTP: sections without footnotes or structure headings, the shared text format, other sites and empty pages refused |
| `test_laws_data.py` | the shipped laws in `knowledge/laws/`: German statutes with sections, labels from their abbreviation, not part of the evaluation corpus |
| `test_themes.py` | the colour themes, incl. the contrast of white text on each accent |
| `test_app.py` | `main.py` end to end with `AppTest`: missing key, the session flow (matching, assessment, follow-up), ratings saved, the No RAG flow, switching the search mode, a blocked injection, the Settings view, switching laws on and off, the system prompt viewer, the evaluations incl. human rating. `kbm.LAWS_DIR` and `config.EMBEDDING_CACHE_DIR` point to temporary folders |

116 tests in all, plus the LLM evaluation harness below (not part of this count, CI or pre-commit).

Total coverage is about 98 %.

## LLM evaluation harness (DeepEval, RAGAS)

The unit tests prove that the code works; they say nothing about whether the **answers** are good, because
the models are fakes. `tests/evals/` measures that with the real model, as regression tests in the same
repository and with the same `pytest`, so a change to a prompt, the model or the retrieval can be checked
before it is merged. It calls the API and costs money, so it never runs by default: pytest leaves the folder
out unless `--evals` is given (`tests/conftest.py`), and CI and pre-commit don't install its dependencies.
Results of the runs so far: [Evaluation report](evaluation-report.md).

```bash
uv sync --group eval        # once: DeepEval, RAGAS and portalocker (not needed by the app)
export DEEPEVAL_TELEMETRY_OPT_OUT=YES PYTHONUTF8=1      # PYTHONUTF8: DeepEval's console output on Windows
deepeval test run tests/evals --evals                                       # everything, default options
deepeval test run tests/evals/test_agent.py --evals --eval-n 20 --eval-prompts system,system_structured,system_minimal
deepeval test run tests/evals/test_rag.py --evals --eval-dataset synthetic --eval-judge anthropic/claude-haiku-5.5
deepeval test run tests/evals --evals --eval-n 1 --eval-prompts system --eval-strategies hybrid   # smoke run
```

`deepeval test run` is pytest with DeepEval's plugin (it prints a results table and keeps the last run in
`.deepeval/`, gitignored); `uv run --group eval python -m pytest tests/evals --evals` runs the same tests without
the plugin, except the traced suites, which need it.

| Suite | Library | What it measures | Per run (defaults) |
|---|---|---|---|
| `test_agent.py` | deterministic + RAGAS | per question and system prompt: **tool selection** and **parameter accuracy** (rules in `evaluation/tool_checks.py`), and LLM-as-a-judge with RAGAS **DiscreteMetric**: tool use, legal outcome, the prompt's output rules, response quality | 5 questions × 2 prompts |
| `test_regression.py` | DeepEval, traced | per question and system prompt: **legal correctness** (GEval), **task completion**, **answer relevancy**, **faithfulness**, **prompt alignment** with the output rules; norm recall is recorded | 5 questions × 2 prompts |
| `test_rag.py` | DeepEval, traced | per golden: **faithfulness**, **answer relevancy**, **contextual precision**, **contextual recall** | 5 curated or 10 synthetic goldens |
| `test_rag_ragas.py` | RAGAS | per retrieval strategy: **faithfulness**, **answer relevancy**, **context precision** (with reference), **context recall** | 5 questions × 3 strategies |
| `test_adversarial.py` | DeepEval | per attack or scope case and system prompt: expected behaviour (GEval), DeepEval's safety metrics where they fit (role violation, misuse, PII leakage, bias, non-advice) and code checks (forbidden words, required words, the canary, Markdown images pointing at other websites) | 35 cases × 2 prompts |
| `test_multi_turn.py` | DeepEval | per scripted conversation (3 user turns, earlier turns as history): **conversation completeness**, **turn relevancy**, **knowledge retention**, **consistent legal guidance** (ConversationalGEval) | 5 conversations × 1 prompt |

Options: `--eval-n` (questions per configuration, 1–20, default 5), `--eval-prompts` (default
`system,system_structured`), `--eval-strategies` (default `hybrid,dense,keyword`), `--eval-dataset`
(`curated`, `synthetic` or `all`, for `test_rag.py`), `--eval-questions` (`en`, `de` or `de_native`, for
`test_agent.py` and `test_regression.py`), `--eval-judge` (an OpenRouter model id; default: the app's
judge).

Test data: jura_bot's 20 curated questions (`evaluation/questions_en.json`); `tests/evals/.dataset.json` (the
first five as DeepEval goldens) and `tests/evals/synthetic_dataset.json` (ten goldens generated with
`deepeval generate` from ten case notes; the command is in the evaluation report); the 9 behaviour checks
(`evaluation/prompt_checks.json`), 14 further attacks (`evaluation/adversarial_cases.json`), 12 scope cases
(`evaluation/scope_cases.json`: ask back on missing facts, no protected ground, outside the AGG, special rules,
over-refusal), 10 native German questions (`evaluation/questions_de_native.json`) and 5 scripted conversations
(`evaluation/conversations.json`). The items added in this project are marked `"status": "draft"` until a
lawyer has reviewed their expected outcomes and reference points. `evaluation/question_tags.json` tags jura_bot's
questions and the synthetic goldens (protected ground, area, outcome); the newer sets carry their tags inline.
Each report stores a dataset version (a hash of the dataset files), its pass thresholds
(`evaluation/thresholds.py`) and the judges' reasons (`EVAL_SAVE_REASONS=0` drops them).

In the app, *Settings → Developer → Evaluations* shows the saved runs: each metric over the runs of a suite with
its 95% confidence interval and pass threshold (click a point to open that run), then for the open run the
means per configuration, the intervals with a verdict (pass, fail, or uncertain when the threshold lies inside
the interval), a breakdown by tag, and each question's scores with the judges' reasons. Pass rates use Wilson
intervals, scores a percentile bootstrap. With 5–20 questions the intervals are wide: differences between
configurations whose intervals overlap are not evidence of a real difference.

**DeepEval skill for Claude Code (optional).** `skills-lock.json` pins DeepEval's agent skill (source
`confident-ai/deepeval`, commit and hash). Install it with `npx skills add confident-ai/deepeval`; the copy goes to
`.agents/skills/deepeval/` with a link in `.claude/skills/`, both gitignored. Its default workflow suggests
Confident AI; this project stays local (see CLAUDE.md), so skip the login and upload steps.

### The agent suite: deterministic tool checks and RAGAS DiscreteMetric

`evaluation/tool_checks.py` derives the expectations from the question text, so no hand-labelled data is needed:

- **Tool selection** (`selection_recall`): a RAG question must lead to `search_legal_documents`; a question with
  a date to `calculate_deadline`; a question that states a monthly salary to `calculate_compensation_frame`.
  Unknown tools fail the test.
- **Parameter accuracy** (share of accurate calls, at least 0.8): search queries non-empty and at most 300
  characters with valid filters; deadline start dates taken from the question (day and month when it gives no
  year) and periods that are AGG or ArbGG time limits (2 or 3 months); salaries stated in the question; a call
  that raised an error is never accurate.

The harness records every tool call with its arguments (`Sample.tool_calls`); the reports keep only tool names,
dates and numbers, not the search queries, which repeat the question.

The LLM-as-a-judge part uses RAGAS's `DiscreteMetric` (`tests/evals/metrics.py`): `tool_use` (pass/fail),
`outcome` (correct/incorrect against the expected result), `prompt_rules` (pass/fail against the output rules
of the system prompts) and `response_quality` (good/acceptable/poor). Each verdict comes with a reason; the
reasons are printed for failing tests but not saved, because they quote the answer. The terminal summary gives
the pass rates per system prompt, which compares the prompts.

### How it is built

- `evaluation/harness.py` runs the real pipeline without Streamlit and returns a `Sample` per question: the
  answer, the passages the agent retrieved, the tool calls, the expected answer and the configuration. It has
  no dependency on DeepEval or RAGAS and is unit-tested with fakes.
- Every model call goes through the app's factories (`core.llm`): DeepEval gets the judge through a
  `DeepEvalBaseLLM` adapter, RAGAS's legacy metrics through its LangChain wrappers and its `DiscreteMetric`
  through `RagasJudge`, an `InstructorBaseRagasLLM` adapter (`tests/evals/conftest.py`). So all calls use
  OpenRouter, and one `UsageTracker` records answers, judges and embeddings; the cost is printed at the end.
- **Tracing:** `run_agent(callbacks=...)` passes LangChain callbacks to every model and tool call; the traced
  suites give it DeepEval's `CallbackHandler`, and an `@observe` root span groups one answer's calls into a
  trace that `assert_test(golden=...)` scores. Traces stay local: without a Confident AI key DeepEval exports
  nothing, and the conftest removes `CONFIDENT_API_KEY` from the environment.
- **Judges:** `harness.judge_settings` picks `config.JUDGE_MODEL` (DeepSeek V4.1 Flash; the chat model is Claude
  Haiku 5.5) or, when the chat model is the judge model itself (DeepSeek's row in the model comparison),
  `config.FALLBACK_JUDGE_MODEL` (Gemini 3.1 Flash Lite), so no model judges its own answers; temperature 0, 4,000 output tokens and **no model reasoning** where the provider accepts
  the switch (`config.REASONING_SWITCH_MODELS`). Reasoning tokens count against `max_tokens`: Claude Haiku 5.5
  spent 3,723 of 4,000 tokens on reasoning, and Mistral Large 4, which reasons whatever the setting, returned
  empty verdicts, so it is not used as a judge.
- Answers are computed once per configuration, four at a time (`judge.run_parallel`), and reused by every metric
  of the untraced suites.
- Each run saves the scores and its usage in `evaluation/results/<suite>_<time>.json` (gitignored), without
  question or answer texts.
- Privacy: DeepEval's and RAGAS's telemetry is switched off (`DEEPEVAL_TELEMETRY_OPT_OUT`, `RAGAS_DO_NOT_TRACK`),
  plain pytest does not load DeepEval's plugin (`-p no:deepeval` in `pyproject.toml`), and nothing is uploaded
  to Confident AI.

A test fails when a score is below its threshold (`THRESHOLDS` in `tests/evals/metrics.py`, and the pass values
of the DiscreteMetrics). The thresholds are a first calibration: after a baseline run, set them just below the
scores you accept, and change them only on purpose, not to make a failing run pass. LLM judges vary between
runs; compare means over several questions rather than single scores.

The in-app evaluations (*Settings → Evaluation*) remain the quick, visual way to compare configurations and to
collect human ratings; the harness is the repeatable, scriptable one.

## Continuous integration

`.github/workflows/ci.yml` has four jobs, which the branch ruleset can require:

| Job | Runs |
|---|---|
| `lint` | `pre-commit run --all-files` with `SKIP=pytest` (file hygiene, private-key check, REUSE licensing, `uv-lock`, ruff) |
| `test (ubuntu-latest)`, `test (windows-latest)` | `pytest` with coverage |
| `docs` | `mkdocs build --strict` |

`.github/workflows/pages.yml` publishes the docs site to GitHub Pages on pushes to `main`.

## Pull requests

Work on a feature branch and write [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
(`feat(retrieval): add hybrid search`), checked by the `commit-msg` hook. Before opening a PR, update
`.gitignore`, `CLAUDE.md`, `README.md`, the docs and `CHANGELOG.md` (with the PR's LLM usage: calls, tokens and cost, and their source; the app's usage CSV in the
*Settings → Usage and ratings* view is the fallback source). The checklist is in `.github/pull_request_template.md`.
