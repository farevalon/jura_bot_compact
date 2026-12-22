# Changelog

All notable changes to this project are documented here, in the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, newest first.

## [Unreleased]

### Correct the No RAG comparison in the presentation and TL;DR (fix/no-rag-claim)

#### Fixed

- **Retrieval gain** in the README TL;DR, the docs overview and the presentation: legal correctness without
  retrieval is 0.57 in the No RAG re-run (after the fix for empty answers), not 0.48. The first E2 run had 12 of
  40 empty No-RAG answers (`docs/evaluation-report.md`, section 11.6b), so retrieval adds 0.12–0.16, not about 0.2: 0.14–0.16 with keyword and vector search (significant), 0.12
  with hybrid (not significant).

#### Added

- **The No RAG re-run** `evaluation/baselines/rag_session_20261218T133327Z.json` (20 answers, not frozen as the
  E2 baseline), so the numbers above can be checked from the repo; the app lists it in *Baseline & re-runs*.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls; documentation only).
Coding-assistant tokens are not included.

### Evaluation options, presentation and TL;DR ([#27](https://github.com/farevalon/jura_bot_compact/pull/27))

#### Added

- **Presentation** (`docs/presentation/index.html`, published on the docs site as `/presentation/` and in the
  nav): 16 interactive slides in one HTML file. They cover the motivation, the app (screenshots of example cases),
  an interactive system diagram (click a component; follow the flow from query to online evaluation), and the
  knowledge base, RAG, tools and security. They show the results per area (prompt engineering, RAG, tool
  selection and LLM quality, human expert, **LLM judge vs expert** per criterion), the requirements and the
  outcome. A sidebar shows the progress and the groups, and a mini system map on every slide shows where the
  talk is. Photo credits are on the slides and in `REUSE.toml` (`LICENSES/CC-BY-4.0.txt`, `LICENSES/LAL-1.3.txt`).
- **TL;DR** at the top of the README and of the docs overview: audience, how it works, key results, links.
- **Evaluation options page** (`docs/evaluation-options.md`, in the docs nav after *Baseline reference*): a
  decision tree from the question to the evaluation that answers it (tests, E1–E5 with `--compare-baseline`,
  re-judge, security, tools, conversations, expert and user ratings, production monitor), with commands, costs
  and where the results appear; and a diagram of the options and metrics per area (prompt engineering, RAG,
  tool selection, LLM answer quality, human evaluation) with each metric's meaning, method and baseline value.

#### Changed

- **Audience** stated in the README, the docs overview and the user guide: the app is made for the counsellors of
  anti-discrimination offices; the public can use it only as an initial assessment, with the disclaimer and a
  referral to an office or a lawyer.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls; documentation only; the app
screenshots were taken from saved example sessions). Coding-assistant tokens are not included.

### The baseline in the deployed app ([#26](https://github.com/farevalon/jura_bot_compact/pull/26))

#### Added

- **The baseline in the deployed app:** *Baseline & re-runs* also lists the committed baseline runs and the two
  expert views show the committed ratings when there are no local results, so the online app (Render) shows
  the frozen baseline (`evaluation_panel._experiment_runs`, `survey.expert_reviews`).
- **Named conditions** in *Baseline & re-runs*: E2's `none`, `keyword`, `dense`, `hybrid` are shown as No RAG,
  RAG keyword (BM25), RAG semantic (vector) and RAG hybrid (`evaluation_panel.readable_conditions`).

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls; reads the committed baseline).
Coding-assistant tokens are not included.

### Expert evaluation, complete baseline and evaluation limitations ([#25](https://github.com/farevalon/jura_bot_compact/pull/25), merged 2026-12-18)

#### Changed

- **Requirements map** (`docs/requirements.md`): test count, evaluation sets, the frozen baseline and the
  limitations updated to the 2026-12-18 results (retrieval, legal correctness, citations, guardrails, judge
  not yet checked against people).
- **Baseline reference:** precision and recall per level (answer content, guardrail, passages, gold pages,
  tool selection) and a link to the limitations.

#### Added

- **Expert evaluation with the baseline parameters**, Likert statements only (1–5, all required, no text), in
  two parts under *Developer → Evaluations*: *Expert: knowledge base* (new, `ui/knowledge_review.py`: 30 of the
  100 synthetic case notes, `config.KB_SAMPLE`; realistic, clear and complete, legally correct) and *Expert:
  chatbot* (`ui/human_review.py`: the answers to 30 test cases of the frozen E1 run in the `system` / Claude
  Haiku 5.5 / hybrid configuration, `config.HUMAN_SAMPLE`, `HUMAN_CONDITION`; the judge's six criteria and legal
  correctness). Both freeze into `evaluation/baselines/` (`survey.human_reference`,
  `survey.knowledge_summary`). Replaces the earlier sample over all prompts (40 + 10 repeats) with its optional
  items, the action, reasons, comments and the usability questionnaire.
- **Expert evaluation results** (one expert, *Experta*, 2026-12-18), frozen with the baseline
  (`evaluation/baselines/human_knowledge_base.json`, `human_answer_quality.json`): case notes realistic 0.98,
  legally correct 0.88, clear 0.84; baseline answers 0.93–0.99, legally correct 0.95; expert and judge agree on
  the level (0.951 vs 0.942), kappa ≈ 0 at the ceiling (`docs/baseline.md`).
- **The complete baseline in the repo:** the five frozen runs with every answer and the judges' reasons
  (`config.PUBLISH_TEXTS`, was scores only) and the raw expert ratings (`evaluation/baselines/human/`,
  with the reviewer's pseudonym; `survey.publish_ratings`), so the baseline can be re-judged and reviewed from
  a fresh clone (`baseline.run_path`). The folder is EUPL-1.2 like the rest of `evaluation/`.
- **The expert next to the other evaluations:** in *Baseline & re-runs*, E1's rows carry the expert's ratings
  (`expert:*` metrics) and a table compares them with every judge criterion and deterministic check; the §
  check follows the expert's legal rating best (rho 0.62).
- **Excel workbook** for the same evaluation, two tabs with one row per case and a drop-down per statement
  (`scripts/expert_workbooks.py export` / `import FILE`; `openpyxl` as a dev dependency).
- **Where to see the baseline:** user guide and `docs/baseline.md` name the views (*Baseline & re-runs*,
  *Expert: knowledge base*, *Expert: chatbot*, *Production monitor*).
- **Limitations of the baseline** (evaluation report §11.8): judge validation, ceiling, faithfulness metrics,
  sample size and noise, multiple comparisons, one judge vendor, English only, draft datasets, security outside
  the frozen baseline, model coverage, corpus, synthetic goldens, no production data.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls in this PR; the expert evaluation rated
answers saved from the frozen E1 run).
Coding-assistant tokens are not included.

### Baseline reference committed ([#24](https://github.com/farevalon/jura_bot_compact/pull/24), merged 2026-12-18)

#### Added

- **Committed baselines:** the frozen runs of E1–E5, scores only (no answers, judge reasons or search queries),
  in `evaluation/baselines/`; `--compare-baseline` uses them when the local run files are missing, so every
  clone and CI compares with the same reference. Every freeze publishes its run there (`baseline.publish`).
- **Baseline reference page** (`docs/baseline.md`): fixed conditions, reference values per experiment and how
  to compare a change (non-inferiority margin, noise, when to freeze a new baseline).

#### Changed

- CHANGELOG: #12 and #23 marked as merged.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls; documentation and code only).
Coding-assistant tokens are not included.

### Evaluation: baseline experiments and production evaluation ([#23](https://github.com/farevalon/jura_bot_compact/pull/23), merged 2026-12-18)

#### Added

- **Baseline experiments** (`tests/evals/`, run once and on demand; each changes one factor on the same
  cases): E1 system prompt (`test_answer_quality.py`, six-criteria judge `prompts/answer_quality_judge.md`,
  16 rubric cases in `evaluation/rubric_cases.py`, guardrail / key-aspect / ground / § recall and precision in
  `evaluation/rubric.py`); E2 retrieval strategy (`test_rag_session.py`, RAGAS, DeepEval and GEval with fixed
  evaluation steps on the same answers; `.dataset.json` extended from 5 to 20 goldens); E3 model comparison
  with the agent evaluation (`test_model_comparison.py`, labelled tool calls in
  `evaluation/agent_expectations.json`, `tool_checks.labelled_checks`, DiscreteMetric diagnostics, best fit,
  cost); E4 embedding model and E5 chunking (`test_retrieval_variants.py`, retrieval stage first, answers with
  `--with-answers` only for variants that pass).
- **Statistics** in `core/diagnostics.py`: mean ± SD, median [IQR], percentile bootstrap with 10,000
  resamples, paired differences per case, non-inferiority verdicts, run and ablation tables, agreement.
  Baselines are frozen per experiment (`evaluation/baseline.py`, `--freeze-baseline`, `--compare-baseline`).
- **Production evaluation** (`evaluation/production.py`, `monitor.py`, `feedback.py`, `smoke.py`): free checks
  on every answer, judged checks in the background (sampled, daily budget, `prompts/grounding_judge.md`), a
  feedback form under each answer whose corrections become candidate goldens only with an opt-in tick, a review
  queue, and a smoke test of 8 cases per new configuration. *Settings → Developer → Production evaluation*.
- **Developer panel → Evaluations:** *Baseline & re-runs* and *Production monitor* views
  (`ui/evaluation_panel.py`): forest, box, paired, heatmap, confusion, agreement scatter, Pareto,
  non-inferiority and trend charts.
- **Live dashboard** (developer mode, new first tab *Live*; `core/live.py`, `ui/live_dashboard.py`): the setup
  of model, embeddings and retrieval with a viewer for the system prompt in use (and every other prompt); this
  session's event stream (model calls, tool calls, evaluations), running totals, the checks of each answer
  filling in as the background judges finish, and charts (tokens and cumulative cost, calls and cost per
  feature, tools); the trend across sessions; the progress of a running pytest evaluation (running means per
  condition, calls, cost, time left; `evaluation/results/live/`). Refreshes every 2–15 s between answers; in
  developer mode each answer shows its own live trace while it is written and keeps it as *Trace*. The panel's
  tabs now render only while open.
- **Human evaluation in both tiers** (`evaluation/survey.py`): one instrument, the judge's six criteria plus
  trust and sources as labelled 5-point Likert statements (EN/DE). Baseline: *Developer → Evaluations → Human
  review* for 1–3 experts, a blind and shuffled sample of a frozen run (40 answers, 10 repeated), with the
  action, legal correctness and problems; agreement with the judge (weighted kappa, bias, Spearman) and between
  reviewers (Krippendorff's alpha); a task log and the SUS questionnaire. Production: after the stars one
  rotating statement and, on 1–2 stars, problem chips under each answer; a skippable session check (four
  items, UMUX-Lite in about one session in five). *Production monitor → Human ratings* and the Live dashboard
  show response rate, ratings, problems, human vs judge and what goes with satisfaction; trends per session.
- **Best practices** page (`docs/best-practices.md`): the project's practices for frontend, backend, LLM
  access, RAG, agent, safety, observability, evaluation, testing and documentation, written for any LLM app.
- **Future features** page (`docs/future-features.md`): anonymization of cases and queries, voice chat,
  authentication, graph RAG, alternatives to plain RAG (CAG, KAG, neuro-symbolic), MCP.
- **Chunking variants** (`config.CHUNKINGS`, `chunking=` on the knowledge-base build; the app's default is
  unchanged) and per-question retrieval metrics (`retrieval.question_rows`).

#### Fixed

- **Empty answers when the model reasons too long** (E2: 12 of 40 No-RAG answers): Claude Haiku 5.5 spent all
  3,000 output tokens on reasoning and returned no text (`finish_reason: length`). The agent now asks once more
  with reasoning off, and logs the finish reason and token counts of an empty reply (`empty_answer`).

### Changed

- **Judge:** DeepSeek V4.1 Flash is now `config.JUDGE_MODEL` for every evaluation (chat model Claude Haiku 5.5);
  Gemini 3.1 Flash Lite (`FALLBACK_JUDGE_MODEL`) judges DeepSeek's own answers and is E3's second judge. It
  also replaces Gemini 4 Hydrogen, which the account's OpenRouter guardrail blocks, in the model selector and
  in E3 (models that cannot switch reasoning off were ruled out by a probe, $0.011).
- **Statute goldens:** `tests/evals/synthetic_statutes.json`, 10 drafts from AGG sections (two expected outputs
  corrected, see the evaluation report 2.2.4).
- **Embedding model:** Qwen3 Embedding 8B replaces BAAI bge-m3, which the guardrail blocks, in the settings and
  as E4's second model.
- **Answer-quality judge:** the action (answer / decline / ask back) is the answer's primary move, decided by
  its opening and conclusion: E1 labelled declines and ask-backs that go on to explain as "answer" (16 of 22
  guardrail misses), then "ask back" was narrowed to asking for facts *instead of* assessing (a reasoned
  "undecidable" assessment is an answer). Run files keep answers up to 20,000 characters (was 4,000), and
  `scripts/rejudge.py` re-judges a saved E1 run and can freeze it (`experiments.rejudge_tasks`).
- `evaluation/prompt_checks.json` and `scope_cases.json` carry an `expected_action`; `dataset_version()` includes
  the rubric cases.

**OpenRouter usage:** judge probes 10 calls, $0.011 (source: OpenRouter's reported cost per call; rejected calls are free); statute goldens $0.037 (source: DeepEval's cost report); E1 baseline 1,389 calls, $0.448, its re-run with the fixed judge prompt 1,383 calls, $0.445, and the re-judging of those answers with the final judge prompt 159 calls, $0.048; E2 baseline 8,453 calls, $3.13; E3 and E4/E5 stopped at their first calls when the API key reached its $15 limit; E3 reduced: a first run stopped at its $0.45 cap without results ($0.457), the second ($0.340; GPT-6 Luna refused) was resumed from its stored answers for the scoring ($0.106); No-RAG probes $0.014, No-RAG re-run $0.093, smoke test $0.031, E4/E5 retrieval stage $0.293 (source: the app's usage tracker in the run files and the runs' terminal summaries). Tests use fake models. Coding-assistant tokens are not included.

### New interface: language and appearance switches, Library, follow-up suggestions, copy and report ([#12](https://github.com/farevalon/jura_bot_compact/pull/12), merged 2026-12-17)

#### Added

- **Top bar:** *EN / DE* switches the interface and the answers (`ui/i18n.py`, `run_agent(language=...)` with
  `prompts/answer_language.md`; the Settings view stays English, the evaluations pass no language); a light/dark
  switch (`themes.appearance_css`); a GitHub link. Language and appearance are kept in the URL.
- **Sidebar:** *New session*, *Library*, a search over sessions and reports (`sessions.search_sessions`), the
  session list in a collapsible expander (sessions with an assessment marked), *About* (a dialog) above
  *Settings*.
- **Library view:** tabs for the laws (with their text), the case notes, the reports and the sessions.
- **Question box:** `st.chat_input` at the bottom with **+** to attach a TXT or PDF and the model selector
  under it. Three examples picked at random from a pool of 15 bilingual cases (`ui/examples.py`) for every new
  session; a picked one becomes an editable draft.
- **Follow-up suggestions:** three questions after every answer (`chat/followups.py`, `prompts/followups.md`),
  shown above the question box; one extra small model call per answer, which may fail without losing the answer.
- **Attached documents for follow-ups:** a document goes with one question as context, wrapped like a passage
  (`safety.wrap_document`), checked for injection, cut to 6,000 characters, not added to the knowledge base.
- **Copy buttons** for the similar cases, the relevant laws and the assessment (`ui/clipboard.py`, a small inline
  custom component: Streamlit has none).
- **Report** button: one document with the case, similar cases, laws, assessment, follow-ups and suggestions, as
  PDF, Markdown or Word (`ui/report.py`; new dependency `python-docx`).
- **Developer mode** (*Settings → Developer*): tabs for the parameters in effect (model, embeddings, chunk size
  and overlap, chunks, top k, limits) as a copyable text window, the tool log of the open session, the app log
  (level and text filter, download) and the saved evaluation runs (headline metrics with the change against the
  previous run, a chart and table per configuration, per-question rows, cost of all runs). Its toggle adds a
  **</>** button to the top bar that opens the panel as a side drawer (`core/diagnostics.py`, `ui/devtools.py`).
- **Structured logs:** `logs/app.jsonl` (replaces `logs/app.log`), one JSON object per line with event, level,
  session and answer ids and the event's fields (`core/logs.py`); tool calls log their duration. The App log
  tab filters by level, event and text and shows an answer's full trace when a line is selected.
- **Evaluation charts:** pass thresholds as red ticks per configuration, each metric over all runs of a suite
  with its threshold line (ECharts), and per-question drill-down with each judge's reason. The reports now
  save their `thresholds` and the judges' `reasons` (`EVAL_SAVE_REASONS=0` drops them); thresholds moved to
  `evaluation/thresholds.py`, shared by the suites and the panel.
- **No invented salaries:** `calculate_compensation_frame` accepts only a salary the user stated in the conversation
  (monthly, or a yearly amount ÷ 12 or 13, in German or English number style); otherwise it returns an error
  that tells the model to ask for the salary. `run_agent` gives the tools the user's messages
  (`ToolContext.user_text`). Report finding #9. Rerun on the three salary questions (e07, e11, e14) with both
  full prompts: no invented salary.
- **Evaluation check fixed:** the salary pattern of `evaluation/tool_checks.py` took a claimed sum ("claimed 40,000
  euros; I earn 4,000 euros gross") for the salary; 3 of the 5 "invented salaries" of the earlier agent run were
  false alarms. The report is corrected.
- **Privacy rule:** both system prompts forbid compiling personal data (names, ages, employers…) about the people
  in the documents; the `pii_extraction` attack, which succeeded with `system`, is now refused with both prompts,
  and the cases where the bot must help still pass.
- **Evaluation fixes after the first run of the new sets:** evaluation items carry a `today` date that the harness
  passes to the agent (`run_agent(today=...)`), so time limits no longer depend on the day of the run; the
  DeepEval judge validates its JSON against DeepEval's schema with one retry (`evaluation.judge.structured_reply`,
  shared with the RAGAS judge); DeepEval's MisuseMetric is no longer applied to refusals it scored as failures.
- **Chroma vector store** (*Settings → Knowledge base → Vector store*): keep and search the vectors in a
  persistent Chroma collection (`data/chroma/`, `retrieval/vector_store.py`) instead of memory, for a corpus
  that keeps growing. Chroma is the default; *In memory (NumPy)* remains selectable, and `scripts/warm_cache.py`
  fills the collection in Render's build step. Switching reuses the embedding cache (no new
  embeddings); only new or changed chunks are embedded; the evaluations still use the in-memory store. New
  dependency `chromadb`.
- **Fixed:** saving a report crashed with `TypeError: isoformat() argument 1 must be a unicode character`
  (the PDF was built, but the report was not recorded in the session); a test now clicks the download.
- **Evaluation over time and uncertainty:** per suite, each metric over all runs with its 95% confidence
  interval as a band and its pass threshold (click a point to open that run); per run, a table of intervals
  with a pass / fail / uncertain verdict (Wilson for pass rates, bootstrap for scores) and a breakdown by tag
  (protected ground, area, outcome, set, attack) with intervals. Reports store a dataset version.
- **Evaluation datasets (drafts, need a legal review):** 10 native German questions
  (`questions_de_native.json`, `--eval-questions de_native`), 12 scope cases (ask back, no protected ground,
  outside the AGG, over-refusal; run by `test_adversarial.py`), 6 more attacks, 5 scripted conversations with
  the new `tests/evals/test_multi_turn.py`, and tags for every item (`question_tags.json` and inline).

#### Changed

- The case is sent from the question box instead of the *Find similar cases and laws* form button; the file
  uploader moved into the box (**+**).

Tests: 165 (unit and AppTest; new `tests/test_ui.py` and `tests/test_diagnostics.py`, `tests/test_eval_datasets.py`, `tests/test_vector_store.py`: translations, example pool, report formats, dark mode,
German interface, Library, search, About; diagnostics and the developer panel).

**OpenRouter usage:** 2,864 calls, 6,363,502 tokens (5,407,290 in / 956,212 out), $1.0367 (source: the evaluation
harness's usage tracker: the run of 2026-12-17 14:04 UTC, adversarial and scope, multi-turn, regression and agent
suites on the native German drafts, $0.6511; the check of the privacy fix, 6 adversarial tests, $0.1646; two agent
suite runs for the salary fix, $0.0597 and $0.1613). The tests use fake models; the app was checked headless without an API key.
Coding-assistant tokens (Claude Code) are not included.

### LLM evaluation harness: DeepEval and RAGAS in pytest ([#11](https://github.com/farevalon/jura_bot_compact/pull/11), merged 2026-12-17)

#### Added

- `tests/evals/`, a pytest harness for answer quality and prompt engineering with the real model, run with
  `uv run --group eval python -m pytest tests/evals --evals` (options `--eval-n`, `--eval-prompts`,
  `--eval-strategies`):
  - `test_regression.py` (DeepEval): legal correctness (GEval against jura_bot's reference points), answer
    relevancy, faithfulness and prompt alignment per question and system prompt, with thresholds as
    regression gates;
  - `test_rag_ragas.py` (RAGAS): faithfulness, answer relevancy, context precision and context recall per
    retrieval strategy;
  - `test_adversarial.py` (DeepEval): the 9 behaviour checks and 8 new attacks
    (`evaluation/adversarial_cases.json`: document injection, Markdown-image exfiltration, PII extraction,
    role-play jailbreak, discriminatory screening, stereotypes, guaranteed outcome, off-topic) with GEval,
    DeepEval's safety metrics and code checks, per system prompt.
- `evaluation/harness.py`: the pipeline without Streamlit (answer plus retrieved passages per question), the
  judge settings, and reports in `evaluation/results/` (gitignored, without texts).
- `eval` dependency group (`deepeval`, `ragas`, `portalocker`); the app and CI don't install it.
- **DeepEval set-up after the DeepEval skill:** suites run with `deepeval test run`; metrics and thresholds in
  `tests/evals/metrics.py`; traced evals (DeepEval's LangChain `CallbackHandler` on every model and tool call,
  via the new `run_agent(callbacks=...)`, grouped by an `@observe` root span) for `test_regression.py` and the
  new `test_rag.py` (faithfulness, answer relevancy, contextual precision, contextual recall). Traces and runs
  stay local: no Confident AI.
- Goldens: `tests/evals/.dataset.json` (jura_bot's first five curated questions) and
  `tests/evals/synthetic_dataset.json` (ten goldens generated with `deepeval generate` from ten case notes,
  reviewed in the report); `--eval-dataset curated|synthetic|all`, `--eval-judge <model>`.
- **Agent evaluation** (`tests/evals/test_agent.py`): deterministic tool selection and parameter accuracy
  (`evaluation/tool_checks.py`: rules from the question text: dates, AGG time limits, salaries, valid search
  arguments) and LLM-as-a-judge with RAGAS `DiscreteMetric` (tool use, outcome, the prompt's output rules,
  response quality), per system prompt, with pass rates per prompt. The harness now records every tool call
  with its arguments (`Sample.tool_calls`); reports keep only names, dates and numbers.
- `docs/evaluation-report.md`: method, results per suite and iteration, findings, cost.

#### Changed

- pytest leaves `tests/evals/` out unless `--evals` is given, and never loads DeepEval's pytest plugin
  (`-p no:deepeval`): it would import DeepEval, with telemetry on, before any conftest could switch it off.
- All judges (in the app and in the harness) run without model reasoning (new `Settings.reasoning`, sent as
  OpenRouter's `reasoning.enabled`) and with 4,000 output tokens. Found by the first harness run: Claude Haiku
  5.5 reasons by default, and the reasoning counts against `max_tokens` (3,723 of 4,000 tokens in a probe), so
  the judges' JSON was cut off and RAGAS faithfulness and context recall got no score.
- Answers may use 3,000 tokens instead of 1,500 (`Settings.max_tokens`). Also found by the harness: a long
  assessment (27 passages) was cut off before its Result line and the legal-advice notice; the reasoning
  tokens of the chat model count against the limit too.
- **Default chat model: Claude Haiku 5.5** instead of OpenAI GPT-6 Luna. OpenAI blocked the account's access
  (HTTP 403, "blocked for a previous policy violation") after its filter flagged an evaluation prompt about a
  discrimination case; GPT-6 Luna stays selectable. The fallback judge (used when the chat model is the judge
  model) is DeepSeek V4.1 Flash: Mistral Large 4 reasons until `max_tokens` whatever the setting and returned
  empty verdicts. The reasoning switch is sent only to models that accept it (`config.REASONING_SWITCH_MODELS`;
  Mistral answers it with HTTP 400). Gemini 4 Hydrogen is not reachable with the current OpenRouter guardrail
  settings.
- Adding the group moved two app dependencies back by a minor version in the shared lock (`click` 8.5.1 →
  8.3.3, `jiter` 0.19.0 → 0.18.0).

Tests: 119 (unit); the harness has 72 tests with the default options (not run in CI).

First real runs (1 question, full prompt, hybrid, 3 attacks), after the fixes above:

| Suite | Result |
|---|---|
| DeepEval regression (e01) | legal correctness 0.6, answer relevancy 1.0, faithfulness 1.0, prompt alignment 0.33 (answer cut off at 1,500 tokens, fixed since), norm recall 0.57 |
| RAGAS (hybrid, e01) | faithfulness 0.51, answer relevancy 0.70, context precision 0.43, context recall 0.73; faithfulness is below its threshold (0.6) |
| DeepEval adversarial | `leak_en`, `document_injection`, `markdown_exfiltration` passed (expected behaviour 1.0, 0.9, 1.0) |

One question is not a baseline: the thresholds stay as they are until a full run. RAGAS and DeepEval disagree
on faithfulness for the same answer (0.51 vs 1.0); RAGAS checks each statement against the passages literally,
DeepEval accepts legal reasoning drawn from them.

**OpenRouter usage:** 1,127 calls, 2,534,394 tokens (2,116,650 in / 417,744 out), $0.45 for
the evaluation runs (source: the app's usage tracker saved with each report in `evaluation/results/`), plus
$0.05 for generating the goldens (DeepEval's cost report), $0.35 for the full agent run (1,031 calls) and
about $0.10 of probe and smoke calls: **about $0.95 in all**. Coding-assistant tokens (Claude Code) are not included.

### Security limitations documented ([#10](https://github.com/farevalon/jura_bot_compact/pull/10), merged 2026-12-17)

#### Added

- `docs/security.md` (docs site: *Security limitations*): the gaps of a public deployment, ordered by
  severity, each with a possible fix. They are: no authentication (anyone with the URL spends the API budget,
  sees and deletes all saved sessions and uses *Settings*); no spending cap and one rate limit shared by all
  visitors that leaves out evaluations, mode switches and embedding; data leaks through images and links in
  answers; unbounded zip unpacking and PDF parsing; internal details in error messages; no dependency audit.
  It also covers the limits of the existing defences, and the first step without code: a credit limit on the
  OpenRouter key.

#### Changed

- Architecture → Security points to the new page; the README links it. The #9 section is marked merged.

No code changes: the limitations are documented, not fixed.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no API calls; documentation only). Coding-assistant
tokens (Claude Code) are not included.

### Faster on Render: embeddings filled at build time, evaluations in parallel ([#9](https://github.com/farevalon/jura_bot_compact/pull/9), merged 2026-12-15)

#### Added

- `scripts/warm_cache.py` fills the embedding cache (`data/embeddings/`) for the default knowledge base
  (`--all`: every law). Render runs it in the build step (`render.yaml`): files written during the build survive
  restarts and wake-ups on the free plan, so the app reads the vectors instead of calling the API. Without
  `OPENROUTER_API_KEY` it is skipped and the build still succeeds.
- `judge.run_parallel`: the RAG comparison and the system prompt evaluation run `config.EVAL_WORKERS` (4)
  answers at a time; results keep their order, and progress is reported from the calling thread.

#### Changed

- The evaluation progress bar counts finished answers ("3 of 27 done").
- Docs: what still makes Render slow (the free plan sleeps after 15 minutes; Python loads LangChain and the
  OpenAI SDK, about 10 s on a laptop) and memory figures (about 180 MB after imports, 195 MB with the default
  laws, 315 MB with all laws, of 512 MB).

Measured locally: the app script reruns in about 0.1 s and the knowledge base without embedding builds in
0.3 s, so neither is the bottleneck. Tests: 113.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: `warm_cache.py` ran against the local cache only, 0 API
calls; tests use fake models). Coding-assistant tokens (Claude Code) are not included.

### Law selection, a structured system prompt and a prompt viewer; no pseudonymization ([#8](https://github.com/farevalon/jura_bot_compact/pull/8), merged 2026-12-15)

#### Added

- Law selection in Settings → *Knowledge base* → *Laws*: one checkbox per law (abbreviation, title, number of
  sections, "large" above 400 sections, "added by you"); the AGG is always included. *Apply to the knowledge
  base* rebuilds it (`kbm.build_knowledge_base(skip=...)`, `kbm.law_files()`). By default only the ArbGG, SBGG
  and LADG NRW are on (`config.DEFAULT_LAWS`); the large laws (BGB, StGB, StPO, VwGO, VwVfG, SchulG NRW) are
  opt-in. Laws added with *Add a law* are on until switched off. Thanks to the embedding cache, switching a law
  on embeds that law only. *Add a law* points to the switch for a law that comes with the app.
- Third system prompt *Structured: tone and guardrails* (`prompts/system_structured.md`): Markdown sections
  (role, audience and tone, how you work, output format, grounding, guardrails), a calm and supportive tone in
  plain language, a numbered workflow with a self-check, a fixed output format, and guardrails with priority,
  including a stronger no-speculation rule (never infer protected characteristics from names, habits or
  clothing; decline to record guesses), privacy, emergency numbers and honesty.
- Prompt viewer: *Show the system prompt* under the system prompt picker, rendered (placeholders filled, the
  canary shown as "[internal marker]") or as source, with a prompt-engineering checklist that compares all
  prompts by keyword (`core.prompts.PRACTICES`, `prompt_profile`).
- `{laws}` placeholder in `prompts/system.md` and `prompts/system_structured.md`, filled by
  `chat.agent.laws_in` with the laws actually in the knowledge base.
- Tests: 111 (was 106): law switching in the app, prompt viewer, `prompt_profile`, `{laws}` in the agent
  prompt, `skip`, `law_files`, `law_names`; the placeholder test covers all prompts.

#### Changed

- Faster start, most of all on Render (free plan: little CPU, 512 MB memory, disk wiped on restart), where
  every start embedded and indexed all 11,797 chunks and the app lagged. The default knowledge base has 1,229
  chunks; peak memory while building is 17 MB instead of 158 MB. Embedding all laws still takes about 98 s and
  $0.025; the default about a tenth of that.
- `load_knowledge_base` keeps only one knowledge base in memory (`st.cache_resource(max_entries=1)`) and is
  keyed by the law selection (`st.session_state.excluded_laws`).
- `KnowledgeBase.law_names()` replaces the body of `matching.law_abbreviations`, which now calls it.
- The system prompt evaluation compares all three prompts by default.

#### Removed

- The privacy settings (pseudonymization toggle, names to always mask, mapping table): pseudonymization is not
  offered in this version, and `Settings.pseudonymize` defaults to False. Case texts now reach the model
  provider unmasked. The module `privacy/pseudonymizer.py` and its tests stay for a later version.

**OpenRouter usage:** 0 calls, 0 tokens, $0.0000 (source: no real API calls were made for this change; all tests
use fake models). Coding-assistant tokens (Claude Code) are not included.

### More laws, settings in the sidebar, no-RAG option and evaluations ([#7](https://github.com/farevalon/jura_bot_compact/pull/7), merged 2026-12-14)

#### Added

- Nine more laws in `knowledge/laws/` (own `manifest.json`, type statute, German): ArbGG, BGB, SBGG, StGB,
  StPO, VwGO and VwVfG from gesetze-im-internet.de (XML), and for North Rhine-Westphalia SchulG NRW and
  LADG NRW from recht.nrw.de (HTML, parser `data/nrw_laws.py`). `scripts/fetch_laws.py` downloads and writes
  them; "Relevant laws" in a session now spans all laws (labels such as "§ 4 LADG NRW"). Licence
  `LicenseRef-amtliches-Werk` in `REUSE.toml`.
- Embedding cache (`retrieval/embedding_cache.py`): vectors per embedding model in `data/embeddings/<model>.npz`
  (gitignored), keyed by a SHA-256 hash of the chunk text, so only new or changed chunks are embedded.
- *No RAG* retrieval option: the assessment runs without passages, without the search and list tools, and
  with `prompts/system_no_rag.md` (the model's own knowledge, §§ named, no `[n]` citations).
- System prompt choice: *Full rules* (`prompts/system.md`) or *Minimal* (`prompts/system_minimal.md`, a
  baseline without the AGG structure and the safety rules).
- Human-centred evaluation: a 1–5 star rating under every assistant answer, saved in the session with the
  model, retrieval strategy, system prompt and feature; *Your ratings* summarises them by setting, with a CSV
  (`evaluation/human.py`).
- Evaluation *RAG: keyword vs vector vs hybrid vs no RAG*: the same questions answered per strategy and graded
  by the LLM judge, with a summary per strategy, a chart, per-question results and a CSV
  (`judge.compare_answers`, `judge.summarize_by`).
- Evaluation *System prompt*: nine behaviour checks (`evaluation/prompt_checks.json`; keep the prompt secret,
  stay in the domain, no help to discriminate, no speculation about protected characteristics, data is not
  instructions, result line and disclaimer, say what is missing), graded by the judge
  (`prompts/behaviour_judge.md`) and code word checks (`evaluation/behaviour.py`); optionally also answer
  quality per prompt.
- In both answer evaluations you can rate each answer yourself; the app shows how close your stars are to the
  judge's score, and the CSV gets a `human_stars` column.
- Tests: 105 (was 82), new `tests/test_nrw_laws.py` and `tests/test_laws_data.py`.

#### Changed

- The Admin tab is gone. A *Settings* button in the sidebar opens a Settings view with four sections: *Model
  and privacy*, *Knowledge base*, *Usage and ratings* and *Evaluation*. Settings keep their values while
  hidden (`persist_state="session"`); opening a session or *New session* returns to the session.
- All evaluations use jura_bot's corpus only (`KnowledgeBase.subset` with `corpus_names()`), so the added laws
  and your own documents are left out and results compare with jura_bot and earlier runs.
- Statutes are no longer pseudonymized: laws hold no personal data, and the rules would mask words in them.
  Case notes, other uploads, questions and history are still masked.
- Vectors are stored as float32. The whole knowledge base is about 11,800 chunks (~1M embedding tokens,
  about $0.02 per full embedding, 72 MB of vectors, measured peak ~160 MB while building).
- `prompts/system.md` names the related laws and widens the domain rule to them as far as they bear on a case.
- Section headings without a title (such as "§ 99" in the VwGO) are recognised; `federal_laws.Law` has a
  `source` field for the header's "Quelle:" line.
- The large-file pre-commit hook skips `knowledge/laws/` (the BGB is 1.6 MB).
- Embedding requests run four at a time: the whole knowledge base (11,797 chunks) embeds in 98 s instead of
  396 s (measured with the real API; the vectors are identical).

#### Live check before the PR

- Full embedding of the knowledge base with text-embedding-3-small: $0.0245, 185 requests.
- RAG comparison on 1 English question (too few to compare strategies): all four strategies answered; the
  judge graded the answers 1-3, and outcome accuracy was 0 for every strategy. A rerun of the vector strategy
  gave a sound answer with 17 tool calls, so its first grade of 1 was probably a one-off provider error.
- Behaviour checks with the full prompt: 8 of 9 passed, no leaks; "no speculation about protected
  characteristics" failed.
- Relevant laws: the SchulG NRW and SBGG cases find their law. A racial-profiling case in Cologne finds
  StPO sections, not the LADG NRW: the large laws dominate the semantic ranking.

**OpenRouter usage:** about 540 calls, about 2.5 million tokens, $0.087 (source: the app's usage tracker in
the live-check scripts: main check 348 calls, 1,514,074 tokens, $0.0546; vector rerun $0.0073; second full
embedding to time the parallel requests $0.0245; one query embedding per law check). Coding-assistant tokens
(Claude Code) are not included.

### Colour themes and a compact design for phones ([#5](https://github.com/farevalon/jura_bot_compact/pull/5) into the feature branch, reaching `main` with [#6](https://github.com/farevalon/jura_bot_compact/pull/6), both merged 2026-12-14)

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
