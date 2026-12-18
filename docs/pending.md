# Pending work

Open tasks, in one place, each with its GitHub issue. When one is done, move it to the CHANGELOG, close the
issue and delete it here. Longer-term ideas
stay in [Architecture → Improvements](architecture.md); the evaluation findings these items come from are in
the [Evaluation report](evaluation-report.md) (section 3.6 and section 7).

Last updated: 2026-12-18.

## Evaluation in German (postponed: English is the reference for now)

The native German drafts were run once on 2026-12-17 ([report, section 3.6](evaluation-report.md)). The German
evaluation is done later; until then the English suites are the reference.

- [ ] ([#13](https://github.com/farevalon/jura_bot_compact/issues/13)) **Legal review of the German drafts** (`evaluation/questions_de_native.json`, `"status": "draft"`): reference
  points, cited sections, expected outcome, and the `today` dates added on 2026-12-17.
- [ ] ([#14](https://github.com/farevalon/jura_bot_compact/issues/14)) **Result line and notice in German answers.** German answers to informal questions never ended with the
  `Result:` line or the not-legal-advice notice (prompt rules 0/20, prompt alignment 0.44; English: 0.55–0.65).
  Options: repeat the closing rules in `prompts/answer_language.md`, or add the notice and check the Result line
  in code. Report finding #10.
- [ ] ([#15](https://github.com/farevalon/jura_bot_compact/issues/15)) **Rerun the German suites** after the two items above, now with the per-question `today` dates and the
  judge's JSON retry: `deepeval test run tests/evals/test_regression.py tests/evals/test_agent.py --evals
  --eval-questions de_native --eval-n 10` (about $0.30); compare with the run of 2026-12-17 in
  *Settings → Developer → Evaluations*.
- [ ] ([#15](https://github.com/farevalon/jura_bot_compact/issues/15)) Run jura_bot's translated German questions (`--eval-questions de`) once for comparison.

## Datasets

- [ ] ([#16](https://github.com/farevalon/jura_bot_compact/issues/16)) Legal review of the other drafts: `scope_cases.json`, the new cases in `adversarial_cases.json`,
  `conversations.json`.
- [ ] ([#17](https://github.com/farevalon/jura_bot_compact/issues/17)) Rerun the adversarial and multi-turn suites once with the fixes of 2026-12-17 (`today` dates, MisuseMetric
  no longer on refusals, judge JSON retry) to get a clean baseline.

## Baseline evaluation (design in the [evaluation report, section 11](evaluation-report.md#11-baseline-experiments-and-production-evaluation))

- [x] Paid baseline runs E1–E5 and the smoke test, frozen on 2026-12-18 (results in section 11.6–11.6e).
- [ ] **Expert evaluation** (*Developer → Evaluations → Expert: knowledge base* and *Expert: chatbot*, or the
  Excel workbook): 30 case notes and 30 baseline answers on Likert statements; calibrates the judge against
  people (replaces "calibrate against about 10 ratings").
- [ ] **System prompt rules** from the results, each measured by a re-run: ask for missing facts first and say
  first when a matter is outside the AGG (E1 guardrail recall, ~$0.45); cite a passage for every legal claim
  (E2 citation accuracy 0.36–0.45).
- [ ] E3 without GPT-6 Luna (OpenAI refuses the account) and Mistral Large 4 (cost): add them when possible.
- [ ] **Legal review** of the rubric cases (`evaluation/rubric_cases.py`), the `expected_action` labels and the
  tool labels (`evaluation/agent_expectations.json`), all drafts.

## Agent and retrieval

- [ ] ([#18](https://github.com/farevalon/jura_bot_compact/issues/18)) **Passage ranking:** rank all passages of a question and keep the best 10–15 (report finding #1).
- [ ] ([#19](https://github.com/farevalon/jura_bot_compact/issues/19)) Clearer criteria for "undecidable" and "partly" in the prompts (without tuning to the test questions).

## Deployment and repository

- [ ] ([#20](https://github.com/farevalon/jura_bot_compact/issues/20)) Render: `chromadb` is now a dependency (bigger build); sync the Blueprint now that #12 is merged. Chroma is now the
  default and is filled in the build step; check the first start on Render (memory, start time).
- [ ] ([#21](https://github.com/farevalon/jura_bot_compact/issues/21)) A look at the new screens in a browser (Library, developer panel, vector store setting).

## Future work

The planned features (anonymization of cases and queries, voice chat, authentication, graph RAG, CAG / KAG / neuro-symbolic RAG, MCP) are described in
[Future features](future-features.md).

- [ ] ([#22](https://github.com/farevalon/jura_bot_compact/issues/22)) Legal sources through MCP (court decisions, EU law): see
  [Architecture → Improvements](architecture.md).
