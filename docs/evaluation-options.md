# Evaluation options

What the project can evaluate, which option answers which question, and which metrics each one reports. The
values are those of the frozen baseline of 2026-12-18 ([Baseline reference](baseline.md)); how the experiments
were designed is in the [evaluation report, section 11](evaluation-report.md#11-baseline-experiments-and-production-evaluation).
In the app, the results are under *Settings → Developer → Evaluations*.

## Which evaluation to run

A decision tree over everything the project can evaluate: start from the question, follow it to the
evaluation, and read the cost on the way. Green boxes cost nothing; orange ones call the API; blue ones need a
person.

```mermaid
flowchart TD
    Q{"What do you want to know?"}
    Q -->|"Does the code still work?"| T["Unit and app tests<br/>pytest, fakes only"]
    Q -->|"Did a change make the answers worse?"| F{"Which factor changed?"}
    Q -->|"Did the judge prompt change?"| RJ["Re-judge the saved E1 answers<br/>scripts/rejudge.py"]
    Q -->|"Is it safe?"| SEC["Adversarial and scope cases<br/>test_adversarial.py"]
    Q -->|"Does it use the tools right?"| TOOL["Tool selection and parameters<br/>test_agent.py, E3"]
    Q -->|"Does it hold a conversation?"| MT["Scripted conversations<br/>test_multi_turn.py"]
    Q -->|"Do people agree?"| H{"Who rates?"}
    Q -->|"Is the live app OK?"| P["Production monitor"]

    F -->|"system prompt"| E1["E1 answer quality"]
    F -->|"retrieval strategy"| E2["E2 RAG session"]
    F -->|"chat model"| E3["E3 model comparison"]
    F -->|"embedding model"| E4["E4 retrieval variants"]
    F -->|"chunking"| E5["E5 retrieval variants"]
    E1 & E2 & E3 & E4 & E5 --> CMP["--compare-baseline<br/>paired difference, 95% interval"]
    CMP -->|"non-inferior"| FR["adopt; --freeze-baseline<br/>commit evaluation/baselines/"]
    CMP -->|"regressed"| REJ["reject the change"]
    CMP -->|"inconclusive"| MORE["more cases or repeats"]
    RJ --> FR

    H -->|"a legal expert"| EX{"Which part?"}
    EX -->|"the knowledge base"| KB["Expert: knowledge base<br/>30 case notes, Likert"]
    EX -->|"the answers"| CB["Expert: chatbot<br/>30 baseline answers, Likert"]
    KB & CB -->|"in the app or the Excel workbook"| HF["Freeze with the baseline<br/>expert vs judge and checks"]
    H -->|"the users"| US["Stars, one rotating statement,<br/>session check"]

    P --> P1["Free checks on every answer"]
    P --> P2["Judged checks, sampled<br/>within a daily budget"]
    P --> P3["Smoke test per new configuration<br/>8 cases against the baseline"]
    P --> P4["Feedback becomes test questions<br/>after review"]

    classDef free fill:#e8f5e9,stroke:#2e7d32
    classDef paid fill:#fff3e0,stroke:#ef6c00
    classDef human fill:#e3f2fd,stroke:#1565c0
    class T,CMP,FR,REJ,MORE,P1 free
    class RJ,SEC,TOOL,MT,E1,E2,E3,E4,E5,P2,P3 paid
    class KB,CB,HF,US,P4 human
```

| Option | Command or place | Measures | Cost (2026-12-18 runs) | Results shown in |
|---|---|---|---|---|
| Unit and app tests | `uv run python -m pytest` | the code and the whole app flow, with fake models | free | terminal, CI |
| E1 system prompt | `uv run --group eval python -m pytest tests/evals/test_answer_quality.py --evals --compare-baseline` | six-criteria judge, guardrail action, aspects, cited § | $0.45 | *Baseline & re-runs → E1* |
| E2 retrieval strategy | `… tests/evals/test_rag_session.py --evals --compare-baseline` | RAGAS, DeepEval, GEval legal correctness on the same answers | $3.13 | *Baseline & re-runs → E2* |
| E3 chat model | `… tests/evals/test_model_comparison.py --evals --compare-baseline` | answer quality, tool selection and parameters, cost | E3–E5 together $1.33 | *Baseline & re-runs → E3* |
| E4 / E5 embedding, chunking | `… tests/evals/test_retrieval_variants.py --evals` (`--with-answers` for stage 2) | hit@k, MRR, context recall and precision | (in the $1.33) | *Baseline & re-runs → E4 / E5* |
| Re-judge | `uv run python scripts/rejudge.py --freeze` | the saved E1 answers with a changed judge prompt | $0.05 | *Baseline & re-runs → E1* |
| Security | `… tests/evals/test_adversarial.py --evals` | 14 attacks and 12 scope cases | about $0.20–0.40 (estimate) | terminal, `evaluation/results/` |
| Tools, conversations | `… tests/evals/test_agent.py`, `test_multi_turn.py --evals` | tool choice and arguments; multi-turn behaviour | under $0.50 (estimate) | terminal, `evaluation/results/` |
| Expert evaluation | *Developer → Evaluations → Expert: knowledge base / Expert: chatbot*, or `scripts/expert_workbooks.py export` | realism and legal quality of the case notes; the answers on seven statements | an expert's time (about 1.5–2 h) | the two expert views; E1 *expert vs other evaluations* |
| User ratings | under each answer in the app | stars, one rotating statement, a short session check | free | *Production monitor* |
| Production monitor | runs by itself in the app | free checks every answer; sampled judge within a daily budget; smoke test per configuration | judged checks within the budget | *Production monitor* |

Every paid run can be capped with `--max-cost`; it keeps every finished answer and resumes, so a stopped run is
not lost. The experiments run on jura_bot's corpus only, never on the added laws or uploads.

## Options and metrics by area

The same options seen by what they evaluate: **prompt engineering**, **RAG**, **tool selection**, the
**quality of the LLM's answers** and the **human evaluation** that checks all of them against people. Each area shows its options (rounded boxes) and the metrics they report;
all metrics are on 0–1 unless noted.

```mermaid
flowchart LR
    subgraph PE["Prompt engineering"]
        direction TB
        PE1(["E1: system, system_minimal,<br/>system_structured"])
        PE2(["Behaviour checks<br/>evaluation/prompt_checks.json"])
        PE3(["Prompt viewer checklist<br/>Settings"])
        PE1 --> PM1["relevance · completeness · actionability<br/>clarity · explanation · tone · overall"]
        PE1 --> PM2["guardrail: recall · precision · FPR<br/>over-refusal · missed guardrail"]
        PE1 --> PM3["aspect recall / precision<br/>§ section recall / precision"]
        PE2 --> PM4["secret prompt · stay in domain · no discrimination<br/>no speculation · data not instructions<br/>result line · missing facts: pass / fail"]
        PE3 --> PM5["practices mentioned<br/>role, tone, workflow, format, guardrails"]
    end

    subgraph RAG["RAG"]
        direction TB
        R1(["E4 / E5: embedding model, chunking<br/>retrieval stage"])
        R2(["E2: No RAG, keyword, semantic, hybrid<br/>answer stage"])
        R1 --> RM1["hit@1 · hit@5 · hit@10 · MRR · recall@10"]
        R1 --> RM2["context recall · context precision<br/>RAGAS and DeepEval"]
        R2 --> RM3["faithfulness · answer relevancy<br/>RAGAS and DeepEval"]
        R2 --> RM4["GEval: legal correctness<br/>grounded legal reasoning · citation accuracy"]
    end

    subgraph TS["Tool selection"]
        direction TB
        T1(["E3 / test_agent.py: labelled tool calls<br/>evaluation/agent_expectations.json"])
        T2(["Production: every answer"])
        T1 --> TM1["tool match · selection precision / recall / F1"]
        T1 --> TM2["parameter match · parameter accuracy"]
        T1 --> TM3["judge: tool selection pass<br/>parameter extraction pass"]
        T2 --> TM4["parameter accuracy · citation integrity"]
    end

    subgraph LQ["LLM answer quality"]
        direction TB
        L1(["E3: Haiku 5.5, DeepSeek V4.1 Flash,<br/>Gemini 3.1 Flash Lite"])
        L3(["Production monitor"])
        L1 --> LM1["overall · faithfulness verdict<br/>cross-check judge · cost · seconds"]
        L3 --> LM3["grounding judge · citation integrity<br/>result line · notice"]
    end

    subgraph HE["Human evaluation"]
        direction TB
        H1(["Expert: knowledge base<br/>30 of 100 case notes"])
        H2(["Expert: chatbot<br/>30 baseline answers of E1"])
        H3(["Expert vs the other evaluations<br/>Baseline & re-runs → E1"])
        H4(["Users in the app"])
        H1 --> HM1["realistic · clear and complete<br/>legally correct: Likert 1–5"]
        H2 --> HM2["the judge's six criteria<br/>+ legally correct: Likert 1–5"]
        H3 --> HM3["expert vs judge: weighted kappa,<br/>within one point, bias, Spearman rho<br/>Krippendorff's alpha with several experts"]
        H4 --> HM4["stars · one rotating statement<br/>reasons for a low rating<br/>session check, UMUX-Lite"]
    end

    H3 -.calibrates.-> PE1
    H3 -.calibrates.-> R2
    H3 -.calibrates.-> L1

    classDef option fill:#e3f2fd,stroke:#1565c0
    classDef metric fill:#f5f5f5,stroke:#757575
    class PE1,PE2,PE3,R1,R2,T1,T2,L1,L3 option
    classDef human fill:#fff8e1,stroke:#f9a825
    class H1,H2,H3,H4,HM1,HM2,HM3,HM4 human
    class PM1,PM2,PM3,PM4,PM5,RM1,RM2,RM3,RM4,TM1,TM2,TM3,TM4,LM1,LM3 metric
```

| Area | Metric | What it tells you | How it is measured | Baseline (2026-12-18) |
|---|---|---|---|---|
| Prompt engineering | judge criteria and *overall* | does the answer address the question, cover what matters, say what to do, read clearly, explain why, in the right tone | LLM judge, six criteria on 1–5, scaled to 0–1 (`prompts/answer_quality_judge.md`) | overall 0.936 (`system`), 0.963 (`system_structured`, significantly better) |
| | guardrail recall / precision / FPR | does it decline or ask back when it should, and only then | judged action against the expected action of 21 guardrail cases | recall 0.57 (`system`) – 0.76 (structured); no false positives |
| | aspect recall / precision | are the expected points of the case in the answer | judge, against the aspects of 16 rubric cases | recall 0.99, precision 0.93 |
| | § section recall / precision | does it cite the expected sections, and only those | deterministic check of the cited § against the expected ones | recall 0.73, precision 0.34; follows the expert's legal rating best (rho 0.62) |
| | behaviour checks | does each rule of the prompt hold | judge verdict **and** a code word check, nine cases | pass / fail per rule |
| RAG | hit@k, MRR, recall@10 | is the gold page among the first k passages, and how high | retrieval only, no LLM, 20 questions with gold pages | hit@1 0.55–0.65, hit@5 0.90–0.95, MRR 0.71–0.75 |
| | context recall / precision | does the context contain what the answer needs, and how much of it is relevant | RAGAS and DeepEval (LLM-judged) | context precision ≈ 0.62; Qwen3 embedding −0.15 recall, so 3-small stays |
| | faithfulness | is every claim supported by the passages | RAGAS (claim by claim) and DeepEval (verdicts) | DeepEval 0.98–0.99, RAGAS 0.59–0.65: two definitions, read both |
| | legal correctness, citation accuracy | is the law applied correctly; do the [n] citations support the claim | GEval with written criteria | legal correctness 0.68; +0.14 to +0.16 over No RAG; citation accuracy 0.36–0.45 |
| Tool selection | tool match, selection F1 | did it call the right tools, no more, no fewer | deterministic, against labelled calls for 22 cases | tool match 0.86 (Haiku); DeepSeek F1 −0.11 |
| | parameter match / accuracy | were the arguments right (dates, amounts, units) | deterministic, rules from the question text | 1.00 (Haiku); Gemini −0.28 |
| | judge passes | the same two questions answered by an LLM judge | RAGAS `DiscreteMetric` | compared with the deterministic checks for agreement |
| LLM answer quality | overall per model, cost, seconds | which model answers best for its price and speed | E3 on 22 cases; a second judge when a model would judge itself | equal quality (0.82–0.86); Haiku best at tools |
| | production checks | does the live app keep its quality | free checks on every answer (citation integrity, result line, notice, parameter accuracy), sampled grounding judge | shown in *Production monitor* |
| Human evaluation | knowledge base: realistic, clear, legally correct | is the knowledge base a sound basis for the answers | a legal expert, 30 of the 100 case notes, Likert 1–5 scaled to 0–1; mean, top-2 share, 95% interval | realistic 0.98, legally correct 0.88, clear and complete 0.84 |
| | chatbot: six criteria + legally correct | do the baseline answers satisfy a person | the same expert, the answers to 30 E1 test cases (`system`, Haiku 5.5, hybrid) | 0.93–0.99 on every statement; legally correct 0.95; all answers 4–5 |
| | expert vs judge | can the LLM judge stand in for a person | weighted kappa, share within one point, bias (judge minus expert), Spearman rho per criterion | same level (0.951 vs 0.942, within one point 97–100%); kappa ≈ 0 at the ceiling |
| | expert vs the deterministic checks | which automatic measure follows the expert's legal judgement | Spearman rho of each check with the expert's *legally correct* | § recall 0.62 (13 answers), judge overall 0.24, guardrail −0.04 |
| | between experts | do experts agree with each other | Krippendorff's alpha (ordinal), only with several experts | not measured: one expert |
| | user ratings | are real users satisfied | stars per answer, one rotating statement (the six criteria, trust, sources), reasons for a low rating, UMUX-Lite in about 1 of 5 sessions | collected in the app, shown in *Production monitor* |

How to read the areas together: prompt changes are judged with E1 and the deterministic checks, retrieval
changes with E4/E5 first (cheap, no answers) and E2 only if retrieval improves, model changes with E3 (quality
**and** tools **and** cost), and the human evaluation tells how far the LLM judge in all of them can be trusted (the dotted *calibrates*
arrows): so far it confirms the judge's level but not its ranking, and points to the § checks as the better
signal of legal correctness.
