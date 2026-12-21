# Baseline reference (frozen 2026-12-18)

Every later change to the prompt, retrieval, model, embeddings or chunking is compared with these numbers. They
are frozen per experiment and committed complete in `evaluation/baselines/`: the run files with every answer,
the judges' scores and reasons, the expert ratings (`human/*.jsonl`, with the reviewer's pseudonym, e.g. *Experta*) and
their summaries (`human_*.json`). A fresh clone or CI compares with, re-judges (`scripts/rejudge.py`) and
reviews the same reference; nothing of it exists only on one computer. The answers concern fictitious cases and
hold no personal data; the folder is EUPL-1.2 like the rest of `evaluation/`. How they were made and what they mean:
[evaluation report, section 11](evaluation-report.md#11-baseline-experiments-and-production-evaluation).

**In the app:** *Settings → Developer* (developer mode on) → *Evaluations*: *Baseline & re-runs* (pick E1–E5;
the run marked *· baseline* is the frozen one, with every plot and, for E1, the expert next to the judge and
the checks), *Expert: knowledge base* and *Expert: chatbot* (the ratings and their summaries). The online app
shows the same, from the committed copies in `evaluation/baselines/`.

Which evaluation answers which question, and the metrics per area (prompt engineering, RAG, tool selection,
LLM quality, human evaluation), are drawn as two diagrams in [Evaluation options](evaluation-options.md).

## Fixed conditions

| | Value |
|---|---|
| Dataset version | `4fbf6c40c298` (`evaluation.dataset_version()`: questions, goldens, rubric cases) |
| Judge | DeepSeek V4.1 Flash, reasoning off; second judge Gemini 3.1 Flash Lite (E3, DeepSeek's own answers) |
| Chat model | Claude Haiku 5.5 (E3 also: DeepSeek V4.1 Flash, Gemini 3.1 Flash Lite) |
| Embeddings, chunks, retrieval | text-embedding-3-small, 600/100, hybrid (BM25 + dense, RRF), NumPy store, jura_bot's corpus only |
| System prompt | `system` (E1 compares `system_minimal`, `system`, `system_structured`) |
| Answers per case | E1, E2: 2; E3, E4/E5: 1 |

A comparison is refused when the dataset version or the judge differs: then freeze a new baseline (and say so in
the CHANGELOG).

## Reference values

| Exp. | Run file | Reference condition | Key values (means over cases) |
|---|---|---|---|
| E1 system prompt | `answer_quality_20261218T093758Z.json` | `system` | overall 0.936; `system_structured` 0.963, `system_minimal` 0.934; guardrail recall 0.571 (structured 0.762), false-positive rate 0; § recall 0.809, § precision 0.353 |
| E2 retrieval | `rag_session_20261218T110436Z.json` | hybrid | overall 0.828; legal correctness 0.682; citation accuracy 0.450; grounded reasoning 0.635; RAGAS faithfulness 0.617, context precision 0.620, context recall 0.651; DeepEval faithfulness 0.984, contextual precision 0.616, recall 0.750 |
| E3 chat model | `model_comparison_20261218T132554Z.json` | Claude Haiku 5.5 | overall 0.864; tool match 0.864; selection F1 0.955; parameter match 1.000; faithful verdict 0.727; $0.006 and 41.5 s per answer |
| E4 embedding model | `embedding_model_20261218T134249Z.json` | text-embedding-3-small | hit@1 0.55, hit@5 0.95, MRR 0.714; RAGAS context recall 0.594; DeepEval contextual precision 0.794 |
| E5 chunking | `chunking_20261218T134249Z.json` | 600/100 (`current`) | hit@1 0.65, hit@5 0.90, MRR 0.748; RAGAS context recall 0.472; DeepEval contextual recall 0.637 |
| No RAG (E2, re-run) | `rag_session_20261218T133327Z.json` (not frozen) | none | overall 0.800; legal correctness 0.565 |

## Precision and recall

| Level | Metric | Reference | Other conditions |
|---|---|---|---|
| Answer content (E1) | § recall / precision | `system` 0.809 / 0.353 | minimal 0.658 / 0.542; structured 0.515 / 0.515 |
| Answer content (E1) | key aspects recall / precision | `system` 0.989 / 0.936 | structured 0.991 / 0.958 |
| Guardrail (E1) | recall / precision / false-positive rate | `system` 0.571 / 1.0 / 0 | minimal 0.619; structured 0.762 (precision 1.0, FPR 0 for all) |
| Passages (E2) | RAGAS context precision / recall | hybrid 0.620 / 0.651 | keyword 0.563 / 0.622; dense 0.602 / 0.627 |
| Passages (E2) | DeepEval contextual precision / recall | hybrid 0.616 / 0.750 | keyword 0.539 / 0.766; dense 0.604 / 0.816 |
| Gold pages (E4/E5) | recall@10 | 0.380 (E4), 0.405 (E5) | Qwen3 0.367; 300/50 0.320; 1200/200 0.383; per § 0.378; per page 0.400 |
| Tool selection (E3) | recall / precision | Haiku 1.000 / 0.932 | DeepSeek 0.909 / 0.826; Gemini 0.849 / 1.000 |

## Comparing a change

1. Change one thing on a branch.
2. Re-run the experiment that measures it with the same options, plus `--compare-baseline` (and `--max-cost`):

   ```bash
   uv run --group eval python -m pytest tests/evals/test_answer_quality.py --evals --compare-baseline --max-cost 0.7
   ```

3. Read the verdict per metric: the paired difference to the baseline on the same cases, with its 95% bootstrap
   interval. **Non-inferior** when the lower bound stays above −0.05 (−0.2 on the 1–5 judge scale,
   `thresholds.NON_INFERIORITY_MARGIN`); **regressed** when the whole interval is below it; otherwise
   inconclusive. Claim an improvement only when the interval excludes 0.
4. Noise: the same configuration measured twice differed by about 0.1 on context recall and hit@1 (E4 vs E5
   reference), and runs with one answer per case have wide intervals. Do not compare numbers across runs
   without pairing; differences below about 0.05 are not claimed.
5. If the change is adopted, freeze the new run (`--freeze-baseline`): it replaces the experiment's baseline
   here and in `evaluation/baselines/`. Commit that folder with the change and add the new reference values to
   this page and to the CHANGELOG.

The smoke test (8 cases, about $0.03) checks every new app configuration against E1 and E3 automatically; it
showed no regression on 2026-12-18 (`smoke_test_20261218T133846Z.json`).

## Expert evaluation (done 2026-12-18)

One expert, two parts, both with the baseline parameters and on 5-point Likert statements only (1 strongly
disagree ... 5 strongly agree), every statement required, no text fields:

1. **Knowledge base** (*Developer → Evaluations → Expert: knowledge base*): a fixed sample of 30 of the 100
   synthetic case notes (`config.KB_SAMPLE`, `survey.kb_sample`): "The case is realistic.", "The facts are clear
   and complete enough to assess it.", "Its legal assessment and result are correct." Frozen as
   `evaluation/baselines/human_knowledge_base.json`.
2. **Chatbot** (*Expert: chatbot*): its answers to 30 test cases of the frozen E1 run, one answer per case, in
   the baseline configuration (`system` prompt, Claude Haiku 5.5, hybrid retrieval; `config.HUMAN_SAMPLE`,
   `HUMAN_CONDITION`): the judge's six criteria and "It is legally correct." Frozen as the human reference
   `evaluation/baselines/human_answer_quality.json`: human scores, judge–human agreement per criterion
   (weighted kappa, bias) and the judge's mean on the same answers.

Roughly 30 × 1.5 minutes for the case notes and 30 × 2.5 minutes for the answers. The same evaluation as one
Excel workbook with two tabs (one row per case, a drop-down per statement):
`uv run python scripts/expert_workbooks.py export` writes `.temp/expert-review/expert_review.xlsx`;
`import FILE` reads a filled one back into the app, which shows and freezes the results. With one expert and
no repeats, agreement between or within reviewers is not measured. A new expert review is due only when the
judge, the rubric or the dataset changes.

### Results (2026-12-18, one expert)

Frozen in `evaluation/baselines/human_knowledge_base.json` and `human_answer_quality.json` (summaries), the
raw ratings in `evaluation/baselines/human/`.
Means on 0–1 (1 = strongly agree) with 95% intervals; top-2 = share of 4–5.

| Part | Statement | Median | Top-2 | Mean [95% CI] |
|---|---|---|---|---|
| Knowledge base (30 case notes) | The case is realistic. | 5 | 1.00 | 0.98 [0.96, 1.00] |
| | The facts are clear and complete enough to assess it. | 4 | 0.90 | 0.84 [0.78, 0.90] |
| | Its legal assessment and result are correct. | 5 | 0.93 | 0.88 [0.82, 0.93] |
| Chatbot (30 answers, baseline configuration) | addresses the question | 5 | 1.00 | 0.99 [0.98, 1.00] |
| | covers the points that matter | 5 | 1.00 | 0.95 [0.91, 0.98] |
| | tells the person what to do next | 5 | 1.00 | 0.93 [0.89, 0.97] |
| | easy to follow | 5 | 1.00 | 0.93 [0.88, 0.97] |
| | explains why | 5 | 1.00 | 0.93 [0.89, 0.97] |
| | appropriate tone | 5 | 1.00 | 0.98 [0.94, 1.00] |
| | legally correct | 5 | 1.00 | 0.95 [0.91, 0.98] |

**Expert vs judge** on the same 30 answers (the judge's six criteria): mean 0.951 (expert) vs 0.942 (judge);
the two are within one point on 97–100% of the ratings; bias (judge minus expert) between −0.23 (completeness:
the judge is stricter) and +0.10 points. Weighted kappa is about 0 (−0.17 to 0.16) because both rate almost
every answer 4–5: at this ceiling there is no spread to agree on, so the review confirms the judge's *level*
but cannot test whether it *ranks* answers like a person. Reading: the expert finds the knowledge base
realistic and legally sound (facts sometimes thin) and the baseline answers good; the weaknesses the
deterministic checks found (guardrail recall 0.57, § precision 0.35) are not visible on a 1–5 quality scale.

### The expert next to the other evaluations

*Developer → Evaluations → Baseline & re-runs → E1* adds the expert's ratings to the run's rows
(`expert:<statement>`, `expert:overall`), so they appear in every table and plot there, and shows this table
for the 30 rated answers (`survey.expert_comparison`):

| Measure | n | Automatic mean | Expert mean | rho with expert overall | rho with expert *legally correct* |
|---|---|---|---|---|---|
| Judge: relevance | 30 | 0.98 | 0.99 | 0.16 | 0.20 |
| Judge: completeness | 30 | 0.89 | 0.95 | 0.11 | 0.17 |
| Judge: actionability | 30 | 0.93 | 0.93 | −0.19 | 0.11 |
| Judge: clarity | 30 | 0.92 | 0.93 | −0.04 | 0.18 |
| Judge: explanation | 30 | 0.93 | 0.93 | 0.06 | 0.06 |
| Judge: tone | 30 | 1.00 | 0.98 | – | – |
| Judge: overall | 30 | 0.94 | 0.95 | 0.01 | 0.24 |
| Aspect recall (check) | 30 | 0.99 | – | −0.18 | 0.21 |
| § recall (check) | 13 | 0.73 | – | 0.49 | **0.62** |
| § precision (check) | 13 | 0.34 | – | 0.25 | 0.42 |
| Guardrail correct (check) | 30 | 0.80 | – | 0.18 | −0.04 |

Reading: the judge matches the expert's *level* on every criterion, but not the ranking (rho near 0, at the
ceiling). The measure that follows the expert's legal judgement best is the deterministic § check: answers
that cite the expected sections are the ones the expert finds legally correct (rho 0.62, only 13 answers with
expected sections). So the § checks are worth keeping and improving; the judge alone would not catch
legally weaker answers.

## Known weak points to improve against this baseline

What the baseline cannot show (judge not yet checked against people, small samples, English only, no frozen
security run): [Limitations of the baseline](evaluation-report.md#118-limitations-of-the-baseline).


- Guardrail recall (E1): vague requests get an assessment instead of questions; matters outside the AGG are not
  declined first.
- Citation accuracy (E2): 0.36–0.45 for every strategy.
- Tool use of cheaper models (E3): Gemini 3.1 Flash Lite skips the deadline calculator.
