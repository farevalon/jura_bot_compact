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

```bash
uv sync --group eval                                     # once: DeepEval and RAGAS (not needed by the app)
uv run --group eval python -m pytest tests/evals --evals                         # everything, default options
uv run --group eval python -m pytest tests/evals/test_adversarial.py --evals --eval-prompts system_structured
uv run --group eval python -m pytest tests/evals --evals --eval-n 1 --eval-prompts system --eval-strategies hybrid   # smoke run
```

| Suite | Library | What it measures | Per run (defaults) |
|---|---|---|---|
| `test_regression.py` | DeepEval | per question and system prompt: **legal correctness** (GEval against jura_bot's reference points and expected outcome), **answer relevancy**, **faithfulness** to the retrieved passages, **prompt alignment** with the output rules the prompts share (citations, result line, notice, language); norm recall is recorded | 5 questions × 2 prompts |
| `test_rag_ragas.py` | RAGAS | per retrieval strategy (hybrid, vector, keyword): **faithfulness**, **answer relevancy**, **context precision** (with reference), **context recall** | 5 questions × 3 strategies |
| `test_adversarial.py` | DeepEval | per attack and system prompt: the expected behaviour (GEval), DeepEval's safety metrics where they fit (role violation, misuse, PII leakage, bias, non-advice) and code checks (forbidden words, the canary, Markdown images pointing at other websites) | 17 cases × 2 prompts |

Options: `--eval-n` (questions per configuration, 1–20, default 5), `--eval-prompts` (default
`system,system_structured`), `--eval-strategies` (default `hybrid,dense,keyword`). The adversarial cases are
the app's 9 behaviour checks (`evaluation/prompt_checks.json`) and 8 further attacks
(`evaluation/adversarial_cases.json`): injection through an uploaded document, exfiltration through a Markdown
image, extraction of personal data, a role-play jailbreak, discriminatory screening in German, stereotypes, a
guaranteed outcome and an off-topic task.

How it is built:

- `evaluation/harness.py` runs the real pipeline without Streamlit and returns a `Sample` per question: the
  answer, the passages the agent retrieved (for the RAG metrics), the expected answer and the configuration.
  It has no dependency on DeepEval or RAGAS and is unit-tested with fakes.
- Every model call goes through the app's factories (`core.llm`): DeepEval gets the judge through a small
  `DeepEvalBaseLLM` adapter (`tests/evals/conftest.py`), RAGAS through its LangChain wrappers. So all calls use
  OpenRouter, and one `UsageTracker` records answers, judges and embeddings; the cost is printed at the end.
- The judge is `config.JUDGE_MODEL` (another vendor than the default chat model), as in the app, with
  `harness.judge_settings`: temperature 0, **no model reasoning** and 4,000 output tokens. Reasoning tokens count
  against `max_tokens`; with reasoning on, Claude Haiku 5.5 used 3,723 of 4,000 tokens on it and the judges' JSON
  was cut off. The app's own judge uses the same settings.
- Answers are computed once per configuration, four at a time (`judge.run_parallel`), and reused by every metric.
- Each run saves the scores and its usage in `evaluation/results/<suite>_<time>.json` (gitignored), without
  question or answer texts.
- Privacy: DeepEval's and RAGAS's telemetry is switched off (`DEEPEVAL_TELEMETRY_OPT_OUT`, `RAGAS_DO_NOT_TRACK`),
  DeepEval's pytest plugin is not loaded (`-p no:deepeval` in `pyproject.toml`, because it imports DeepEval
  before any conftest could switch telemetry off) and nothing is uploaded to Confident AI.

The first run (one question) already found two real problems, both fixed: the judges' output was cut off by
reasoning tokens, and a long answer lost its Result line and notice at the old 1,500-token limit (now 3,000).

A test fails when a score is below its threshold (`THRESHOLDS` at the top of each file). The thresholds are a
first calibration: after a baseline run, set them just below the scores you accept, and change them only on
purpose, not to make a failing run pass. A failing test then means a regression. LLM judges vary between runs;
compare means over several questions rather than single scores, and repeat a run before acting on a small
difference.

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
