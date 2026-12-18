# Best practices

What this project does on purpose, written for any LLM application, not only legal ones. Each practice says
what to do, why, and where this repository does it, so it can be copied as a pattern. Its scale: a
single-user Streamlit app with RAG and a tool-calling agent, deployed as one web service.

Contents: [Project and code](#project-and-code) · [Frontend](#frontend-streamlit) · [Backend](#backend) ·
[LLM access](#llm-access) · [RAG](#retrieval-rag) · [Agent](#agent-and-tool-calling) ·
[Safety](#safety-and-privacy) · [Observability](#observability) · [Evaluation](#evaluation) ·
[Testing](#testing-and-ci) · [Documentation](#documentation) · [Working with a coding assistant](#working-with-a-coding-assistant)

## Project and code

- **One entry point, logic in a package.** `main.py` wires the UI; everything else is in `src/<package>/`
  (src layout, so tests never import an uninstalled copy).
- **Folders named after what they do:** `core/` (config, LLM client, prompts, usage, logs), `retrieval/`,
  `chat/` (agent and tools), `evaluation/`, `ui/`, `data/`. No `utils/` or `helpers/`: a generic folder says
  nothing about where code belongs.
- **One config object.** Every setting (models, limits, paths, chunking) is in `core/config.py`; secrets come
  from the environment, documented in a committed `.env.example` with empty values.
- **Prompts are files**, not strings in code: `prompts/*.md`, with a marker that splits the system and human
  parts and named placeholders. They change more often than code and are reviewed as text.
- **Reproducible environment:** `uv` with `pyproject.toml` and a committed `uv.lock`; dev and evaluation
  tools in separate dependency groups (`uv sync`, `uv sync --group eval`), so the app installs lean.
- **Generated data in gitignored folders** with clear names (`data/`, `sessions/`, `logs/`,
  `evaluation/results/`); `docs/` holds documentation only.

## Frontend (Streamlit)

- **No business logic in the UI.** UI modules render data that other modules produce, so the logic can be
  tested without a browser.
- **State in one place:** session-state defaults are set once at the top of the script; widgets that must
  keep their value while hidden use `persist_state="session"`; repeated widgets get keys derived from a stable
  id (`f"rate_{message_id}"`).
- **Cache the expensive, filter the cheap.** The knowledge base is a `st.cache_resource` with
  `max_entries=1` (one in memory); files read for charts are `st.cache_data` keyed by their modification
  time, so a changed file is re-read and an unchanged one is not.
- **Partial reruns:** independent panels are `st.fragment`s; live views refresh with
  `st.fragment(run_every=...)` instead of a `while True` loop. Tabs that do work render only while open
  (`st.tabs(..., on_change="rerun")` and `tab.open`).
- **Know the execution model.** A session runs one script at a time, so a timed fragment cannot refresh while
  a long call runs. Show progress *inside* that call instead (`st.status` written from the call's own
  callbacks), and keep the result (here the answer's trace) for later.
- **Native elements first:** `st.segmented_control` and `st.pills` for a few options, `st.dialog` as a side
  drawer, `st.echarts_chart` for every chart on a page (one chart library per page), Material icons. Custom
  CSS only where asked for, and only on keyed elements.
- **Accessible by default:** every chart and table gets an `alt=` text that states its point, every input a
  real label, icon-only buttons a descriptive icon and help text.
- **Validate at the boundary and in the widget:** `max_chars`, upload size and type limits, plus the same
  checks in code with a clear message.
- **Two languages through one table:** all UI text in a dictionary per language with the same keys and
  placeholders, checked by a test; the model gets the answer language as an instruction.

## Backend

- **One responsibility per module** (config, LLM client, retrieval, tools, sessions, logging), each testable
  alone.
- **Each external source fails on its own.** A failed download, side task or background check is logged and
  reported; it never takes the main answer down. Broad `except Exception` only at such boundaries, with a
  comment saying why.
- **Side tasks in the background:** checks that are not needed for the answer run in a small thread pool
  after it is shown; the pool is replaceable in tests.
- **Persistence is plain files** where that is enough: sessions as JSON, monitor scores as JSON lines per
  session, the embedding cache as NumPy keyed by a hash of the text. Easy to inspect, back up and delete.
- **Incremental work:** a fingerprint of the shipped documents decides full rebuilds; an added file is
  embedded alone; embeddings are cached by content hash, so switching a document on costs only that document.
- **Deployment as code** (`render.yaml`): the build step fills the caches, so the first request is fast.

## LLM access

- **One factory per client type** (`get_chat_model`, `get_embeddings`): settings, headers, timeouts and usage
  tracking apply everywhere, and tests replace exactly two functions.
- **One gateway, many vendors.** OpenRouter through the OpenAI-compatible client makes models of several
  vendors a setting, and lets the judge come from another vendor than the chat model.
- **Track every call:** feature, model, input and output tokens, cost, and whether the cost was reported or
  estimated; running totals in the UI and a CSV export. Cost regressions become visible.
- **Check the account before choosing models.** A provider's guardrails or a model's mandatory reasoning can
  block a choice; probe the candidates with one cheap call each and record why some were ruled out.
- **Reasoning tokens count against `max_tokens`:** switch reasoning off for judges and short tasks where the
  model allows it, and keep a list of the models that do.
- **Temperature 0 for judges and extraction;** the chat model's settings are part of the configuration that
  results are compared under.

## Retrieval (RAG)

- **Chunk with a documented choice** (size, overlap, boundaries such as pages or sections) and keep source,
  page and type metadata on every chunk, so answers can cite them.
- **Hybrid retrieval:** dense and keyword (BM25) rankings fused with Reciprocal Rank Fusion; query translation
  (multi-query, step-back) embeds all variants in one request.
- **Structured filters** (document type, language) before ranking.
- **One vector collection per embedding model,** so switching models never mixes vector sizes.
- **Show the retrieval:** each search returns a trace (query variants, filters, per-ranking hits, fused
  result) that the UI can draw; numbered citations link the answer to its sources.
- **Measure before claiming:** retrieval metrics (hit@k, MRR, context recall and precision) per strategy,
  embedding model and chunking, on the same questions.

## Agent and tool calling

- **A loop you can read:** a manual tool-calling loop (`bind_tools`, one `ToolMessage` per call), capped at a
  fixed number of steps; at the cap the model must answer from what it has.
- **Tools for the model:** `@tool` functions with type hints (`Literal` for choices) and docstrings written
  for the model; tools are built per question around a context object that collects citations and steps.
- **Errors are text.** Unknown tools and tool exceptions become messages the model can react to, not crashes.
- **Bound the model's arguments** (lengths, list sizes): a prompt injection can steer them.
- **Deterministic work in code:** deadlines and amounts are calculated by tools, not by the model.
- **Show what the agent did:** every answer keeps its tool calls with arguments, results and durations, shown
  under the answer and in a tool log.

## Safety and privacy

- **Documents and tool output are data, never instructions:** wrap retrieved passages, tell the model so in
  the system prompt, and scan for injection patterns.
- **Detect leaks:** a canary string in the system prompt and a check that it never appears in an answer.
- **Scope the assistant** to its domain, decline unrelated requests, add domain rules (disclaimers,
  referrals to professionals) and evaluate them like any other behaviour.
- **Limits:** input size, rate limit per session, tool-step cap, a daily budget for background judges.
- **Personal data stays local and out of logs:** logs and monitor files hold ids, counts, timings and scores
  only; user text lives in gitignored folders, and feedback becomes test data only with explicit consent.
- **Write the known gaps down** (`docs/security.md`: no login, no spending cap...) and update the list when
  one is fixed; prompt rules can be bypassed and the docs say so.
- **Keep evaluation local** unless decided otherwise: telemetry of evaluation libraries off, no uploads to
  hosted dashboards.

## Observability

- **Structured logs:** one JSON object per line with an event name and fields; the session and answer ids
  come from context variables, so deep code logs them without passing them around. Background threads set
  them explicitly.
- **A live view built on the log:** a logging handler copies every event into an in-memory ring buffer that
  the UI reads; short-lived events (a call starting) go to the buffer only. One source for the log file, the
  live dashboard and per-answer traces.
- **A developer mode** in the app: the parameters in effect, the prompt in use, the tool log, the log viewer
  with per-answer traces, and the evaluation results; off for normal users.
- **Long runs report progress:** batch jobs (evaluations) write one progress line per task, so another
  process (the app) can show them running.

## Evaluation

- **Two tiers.** A *baseline* (offline experiments, run once and on demand) decides what to ship; a
  *production* tier (cheap checks on every answer, sampled judged checks within a budget, user feedback)
  watches what ships.
- **One factor per experiment, paired cases.** Every condition answers the same cases (system prompt,
  retrieval strategy, model, embedding model, chunking each in their own experiment), so differences are
  per case, not between samples.
- **Statistics that fit small samples:** percentile bootstrap intervals, paired differences with the case as
  the resampling unit, repeats for non-deterministic answers, and non-inferiority against a frozen baseline
  (a margin decided in advance) instead of "the number went down a bit".
- **Freeze baselines with their context:** dataset version, judge model and repeats are stored with each
  run; runs compare only on equal terms.
- **Code checks first, judges second.** Citations exist, sections appear in the sources, the result line is
  there, the tool arguments are right: free, exact and fast. LLM judges only for what code cannot check.
- **Judges from another vendor,** at temperature 0, with a rubric that defines each score level and asks for
  a reason before the score; a second judge on part of the data, and agreement with human ratings, before
  trusting a judge.
- **Define the judge's labels precisely** and read failures before believing a metric: a low guardrail
  recall here was a labelling rule ("an answer that declines and then explains"), not a model failure.
- **Keep whole answers in the run files,** so a run can be re-judged after a judge fix without paying for the
  answers again.
- **Datasets are versioned and reviewed:** curated questions, synthetic goldens from the documents (generated
  by a different model than the one tested), adversarial and out-of-scope cases, multi-turn scripts; drafts
  are marked as such until a domain expert reviews them, and the questions never enter the knowledge base.
- **Retrieval before answers:** cheap retrieval metrics screen variants; only the ones that pass get the
  expensive answer-quality stage.
- **Report cost with results:** every run stores its calls and cost; estimate before running, measure after.

## Testing and CI

- **No network, no keys in tests:** fake chat models (scripted replies, a `bind_tools` override), fake
  embeddings and fake HTTP; real-API evaluations live in a separate suite that runs only with a flag.
- **Test the entry point end to end** with Streamlit's `AppTest` (submit a case, click, check elements), and
  every principal function, including failure paths: missing key, bad input, failing source, empty results.
- **Isolate side effects:** autouse fixtures redirect caches, stores, logs and result folders to temporary
  directories and replace background pools.
- **Test prompts as code:** each prompt's placeholders match what the code passes.
- **Pre-commit mirrored in CI:** hygiene hooks, ruff (lint and format), the lock check, licence check,
  Conventional Commits and pytest run locally and in CI with the same config; CI jobs keep the names that
  branch protection requires.
- **Check the running app** too: a headless instance driven over its agent API, with the console watched
  for warnings.

## Documentation

- **One docs site** (MkDocs, built with `--strict` in CI, published on GitHub Pages): overview, user guide
  for non-coders, setup, architecture with diagrams, development, security limitations, requirements map,
  evaluation report, pending work, future features, an API reference generated from docstrings, and the
  changelog.
- **A user guide for people who do not code:** install steps including API keys, each screen, privacy and
  cost, an FAQ of real errors; a five-step short version in the README.
- **CHANGELOG per pull request** (Keep a Changelog) with each PR's **LLM usage**: calls, tokens, cost and its
  source, and what the source misses.
- **An evaluation report** with the method, the datasets, the results with intervals, what was tested and
  what was not, and the cost.
- **Open work as issues,** mirrored in `docs/pending.md`; planned features in `docs/future-features.md`.
- **Docs change with the code,** in the same pull request: README, user guide, architecture, the assistant's
  instructions file (`CLAUDE.md`), changelog.
- **Licence information per file** (REUSE), so reused data and code keep their licences.

## Working with a coding assistant

- **An instructions file** (`CLAUDE.md`) with commands, architecture and non-obvious conventions, kept in step
  with the code.
- **Ask before outward-facing or paid actions** (pushing, opening pull requests, API spend); local commits on
  a feature branch are fine.
- **Verify, then report:** tests, linters, docs build and a headless run, and say what was not verified (for
  example no real API call).
- **Reuse before adding:** existing helpers (the parallel runner, the chart specs, the statistics) instead of
  new one-off mechanisms.
