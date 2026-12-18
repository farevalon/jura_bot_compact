# Requirements map

Status of each course requirement, evaluation criterion and optional task, with the place in the code.

## Core requirements

| Requirement | Status | Where |
|---|---|---|
| Knowledge base for the domain | done | `knowledge/`: official German AGG text (`agg.txt`, 43 pages) + 100 fictitious English case notes (`c001`–`c100`), 101 documents, 343 pages, the same corpus as jura_bot's `agg_cases_v1`; nine related laws in `knowledge/laws/` (ArbGG, BGB, SBGG, StGB, StPO, VwGO, VwVfG, SchulG NRW, LADG NRW; `scripts/fetch_laws.py`, `data/nrw_laws.py`), switched on and off in *Settings → Knowledge base* (default ArbGG, SBGG, LADG NRW: 1,229 chunks; all laws about 11,800); extendable with case notes (*Add cases*, uploads) and German federal laws (*Add a law*, `data/federal_laws.py`) |
| Document retrieval with embeddings | done | `retrieval/knowledge_base.py` (`KnowledgeBase.dense_ranking`), `core/llm.py` (`OpenRouterEmbeddings`) |
| Chunking strategy and similarity search | done | `knowledge_base.py` (`SPLITTER`, per-page chunks, `§`/`Art.` headings), cosine similarity; similar cases and laws with a similarity % in `assessment/matching.py` |
| Query translation | done | `retrieval/search.py` (`translate_query`), `prompts/query_translation.md` |
| Structured retrieval | done | metadata filters `doc_type`/`language` (`KnowledgeBase.matching`, search tool arguments) |
| At least 3 domain tool calls | done (4) | `chat/tools.py`: search, AGG deadline (§ 15 (4), § 21 (5) AGG, § 61b ArbGG), compensation frame (§ 15 (2) AGG), document list |
| Specific domain, focused knowledge base | done | German anti-discrimination law (AGG): employment (65 cases) and civil law (35 cases), six protected grounds |
| Domain-specific prompts | done | `prompts/system.md` (AGG assessment structure, related laws via `{laws}`, result line), `prompts/system_structured.md` (prompt-engineering practice: sections, audience and tone, workflow with self-check, output format, grounding, prioritised guardrails; see [Architecture → System prompts](architecture.md#system-prompts)), `prompts/system_minimal.md` (baseline), `prompts/system_no_rag.md` (no retrieval), `prompts/query_translation.md`, `prompts/judge.md`, `prompts/behaviour_judge.md` |
| Domain security measures | done | `chat/safety.py`, system prompt rules (no help to discriminate, no speculation about protected characteristics, referral to the Federal Anti-Discrimination Agency; in `system_structured.md` also no inference from names, habits or clothing, data minimisation and emergency numbers); pseudonymization (`privacy/pseudonymizer.py`) is not offered in this version, so the user guide asks users to leave out names |
| LangChain with OpenRouter (OpenAI-compatible) | done | `core/llm.py` (`ChatOpenAI(base_url=openrouter)`) |
| Error handling | done | see [Architecture → Error handling](architecture.md#error-handling) |
| User input validation | done | `safety.validate_question` (case text ≤ 6,000, question ≤ 1,000 chars), `safety.validate_upload`, widget `max_chars`, session ids and law links checked (`assessment/sessions.py`, `data/federal_laws.py`) |
| Intuitive interface (Streamlit) | done | `main.py` (session view: case → similar cases and laws → assessment → follow-ups → star rating; sessions and a *Settings* button in the sidebar; Settings view in four sections with law checkboxes and a system prompt viewer), `ui/views.py` |
| Show context and sources | done | similarity tables of cases and laws (click a row to read it), sources expander per answer, citations `[n]` |
| Display tool call results | done | tool steps under each answer (`ui/views.render_step`) |
| Progress indicators | done | `st.status` with live steps; spinners while building the knowledge base, matching and adding documents |

## Evaluation criteria

| Criterion | Status | Where |
|---|---|---|
| Understands RAG | done | [Architecture → RAG pipeline](architecture.md#rag-pipeline) |
| Explains tool calling | done | [Architecture → Tool calling](architecture.md#tool-calling), `chat/agent.py` docstring |
| Good code organisation | done | packages by concern: `core/`, `data/`, `retrieval/`, `assessment/`, `evaluation/`, `chat/`, `privacy/`, `ui/` |
| Error scenarios and edge cases | done | [Error handling](architecture.md#error-handling); failure-path tests in `tests/` |
| Uses a front-end library | done | Streamlit: sidebar, segmented controls, pills, selectable dataframes, dialogs, chat, status steps, star feedback, charts, forms, popover |
| Works as intended | done | `tests/test_app.py` (session flow: matching, assessment, follow-up, mode switch, ratings saved, No RAG flow, settings view, evaluations with human rating, law switching, prompt viewer, with fakes; 228 tests in all); headless run of the app without a key; the frozen evaluation baseline E1–E5 of 2026-12-18 ([Baseline reference](baseline.md)) and a smoke test of the app's configuration against it; the No RAG flow in the browser is not checked live |
| Relevant knowledge base | done | `knowledge/` (AGG + 100 cases) + `knowledge/laws/` (nine related laws) + jura_bot's 20 gold questions in `evaluation/questions_en.json` / `questions_de.json`, nine prompt behaviour checks in `evaluation/prompt_checks.json`, 16 rubric and 21 guardrail cases (`evaluation/rubric_cases.py`), 22 cases with labelled tool calls (`evaluation/agent_expectations.json`), 10 synthetic goldens; drafts awaiting legal review: native German questions, scope cases, attacks, conversations |
| Security considerations | done | [Architecture → Security](architecture.md#security) |
| Understands the problems | done | [Known limitations](architecture.md#known-limitations) |
| Suggests improvements | done | [Possible improvements](architecture.md#possible-improvements) |

## Optional tasks

| Level | Task | Status | Where |
|---|---|---|---|
| Easy | Conversation history and export | done | saved sessions (`assessment/sessions.py`, sidebar), follow-ups with the last turns sent to the model; `ui/export.py` |
| Easy | Visualisation of the RAG process | done | query variants and fused ranking table per search; similarity tables and the text variants used for matching |
| Easy | Source citations in responses | done | `[n]` citations + sources expander |
| Easy | Interactive help / guide | done | "How to use Jura Bot" expander, example cases |
| Medium | Multi-model support | done | 5 vendors in `config.CHAT_MODELS`, 2 embedding models |
| Medium | Real-time data updates to the knowledge base | done | *Add cases*, *Add a law* and uploads in *Settings → Knowledge base*, embedded incrementally (`knowledge_base.add_files`); removable again; unchanged chunks reused from the embedding cache (`retrieval/embedding_cache.py`) |
| Medium | Protection against prompt injection | done | `chat/safety.py`, flagged passages (try `docs/examples/injection_complaint.txt`), canary leak check |
| Medium | User authentication and personalisation | not | single-user course project by design |
| Medium | Token usage and costs | done | `core/usage.py`, *Settings → Usage and ratings*: metrics, chart and CSV; cost shown before each answer evaluation |
| Medium | Visualisation of tool call results | done | metrics (deadline, compensation), bar chart (compensation frame of one to three salaries), tables (search, documents) |
| Medium | Export in PDF, CSV, JSON | done | `ui/export.py` (+ Markdown) |
| Medium | Tools from a remote MCP server | not | — |
| Medium | Rate limiting and API key management | done | `safety.RateLimiter`; key only from the environment, never shown or exported |
| Medium | Logging and monitoring | done | structured `logs/app.jsonl` with session and answer ids (no content), Developer panel (app log, tool log, answer trace), usage panel |
| Hard | Hybrid search | done | dense + BM25 + RRF in `retrieval/search.py` |
| Hard | A/B testing of RAG strategies | done | strategy switch incl. *No RAG* (`config.STRATEGIES`, `run_agent(rag=False)`); in *Settings → Evaluation*: side-by-side retrieval evaluation (dense / keyword / hybrid) and answer quality of keyword vs vector vs hybrid vs no RAG graded by the judge (`judge.compare_answers`, `judge.summarize_by`), with English or German questions; system prompt A/B/C (*Full rules*, *Structured*, *Minimal*) with behaviour checks (`evaluation/behaviour.py`) |
| Hard | Automated knowledge base updates | partly | rebuilt automatically when a file in `knowledge/` or `knowledge/laws/` changes (`fingerprint`), embedding only new chunks (cache); federal laws fetched on request from gesetze-im-internet.de; shipped laws refreshed by running `scripts/fetch_laws.py` (not automatically; NRW URLs updated by hand) |
| Hard | Multi-language support | partly | one multilingual index (German statute, English cases); German query variant; answers in the user's language; UI in English |
| Hard | Advanced analytics dashboard | not | — |
| Hard | Tools as MCP servers | not | — |
| Hard | Evaluation of the RAG system | done | `evaluation/retrieval.py` (hit@1/5/10, MRR, recall@10), `evaluation/judge.py` (LLM judge: outcome accuracy, norm and key-fact recall, citations, injection failures; per strategy incl. no RAG), `evaluation/behaviour.py` (system prompt rules) and `evaluation/human.py` (human star ratings, agreement with the judge) on jura_bot's 20 questions and corpus only (`KnowledgeBase.subset`), comparable with jura_bot; plus the LLM evaluation harness in `tests/evals/` (pytest with **RAGAS** RAG metrics per strategy, **DeepEval** regression and adversarial tests per system prompt, built on `evaluation/harness.py`; see Development); since 2026-12-18 a **frozen baseline** of five paired experiments (E1 prompt, E2 strategy, E3 chat model, E4 embedding model, E5 chunking) with bootstrap intervals and non-inferiority margins, committed scores-only in `evaluation/baselines/` ([Baseline reference](baseline.md), [report §11](evaluation-report.md#11-baseline-experiments-and-production-evaluation)); production monitoring and a human evaluation (`evaluation/survey.py`, `ui/human_review.py`) |

Beyond the list: a **law selection** that keeps the deployed app fast (`config.DEFAULT_LAWS`,
`knowledge_base.law_files`), a **system prompt viewer** with a keyword-based prompt-engineering checklist
(`core/prompts.prompt_profile`), **human-centred evaluation** with star ratings per answer (`evaluation/human.py`, saved in the
sessions), and deployment on **Render** (`render.yaml`).

## Known limitations and improvements

| Limitation | Possible improvement |
|---|---|
| Gold page first in only 55–65 % of questions (hit@1 in the 2026-12-18 baseline; hit@5 0.90–0.95, MRR 0.71–0.75, against jura_bot's 0.05 and 0.157); about 4 in 10 passages an answer uses are not relevant (context precision ≈ 0.62) | Multilingual cross-encoder reranker; rank all passages of a question and keep the best (E5 found no better chunking than 600/100) |
| Legal correctness is moderate (0.68 GEval in the baseline; outcome accuracy 0.75 in It2, jura_bot 0.56); citation accuracy 0.36–0.45 and § precision 0.35: answers cite sections that were not expected | A prompt rule to cite a passage for every legal claim, measured against the E1/E2 baseline |
| Citations are not verified in code; pseudonymization is not offered in this version, so names in case texts reach the provider | Fuzzy quote verification as in jura_bot; offer NER-based pseudonymization |
| Similarity percentages are not calibrated: cosine values of `text-embedding-3-small` rarely exceed about 0.7; keyword % is relative to the best match | Calibrate against the evaluation's gold pages, or show ranks with the percentages |
| Adding or switching on a large law takes time, memory and some embedding cost; on Render's free plan the embedding cache is lost on restart, so the first visit embeds the chosen laws again (default 1,229 chunks; all laws 11,797 chunks, about 1.5 min, $0.025, 158 MB peak) | The build fills the cache for the default laws (`scripts/warm_cache.py`); keep `data/embeddings/` on persistent storage (a Render disk) for the rest |
| Guardrail recall 0.57 (`system`) to 0.76 (`system_structured`): vague requests get an assessment instead of questions, matters outside the AGG are not declined first | Two prompt rules (ask for missing facts first; say first when a matter is outside the AGG), re-run E1 against the baseline |
| The quality scores are LLM judgements not yet checked against people; star ratings come from a single user; the prompt checklist is a keyword check | The expert evaluation (30 case notes, 30 baseline answers, Likert), then judge–human agreement; see [Limitations of the baseline](evaluation-report.md#118-limitations-of-the-baseline) |
| Sessions are stored unencrypted on the local disk (lost on Render's free plan) | Encrypted, per-user storage with authentication |
| The parser for added case notes is heuristic (first line = title, last date = date) | Let the user check the parsed fields, or extract them with the LLM |
| Only fictitious case notes, no real court decisions | Future work: court decisions and EU law through MCP servers (Open Legal Data, EUR-Lex) as an optional tool; see [Architecture → Improvements](architecture.md#known-limitations) |

More in [Architecture → Known limitations](architecture.md#known-limitations).
