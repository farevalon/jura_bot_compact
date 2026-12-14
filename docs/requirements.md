# Requirements map

Status of each course requirement, evaluation criterion and optional task, with the place in the code.

## Core requirements

| Requirement | Status | Where |
|---|---|---|
| Knowledge base for the domain | done | `knowledge/`: official German AGG text (`agg.txt`, 43 pages) + 100 fictitious English case notes (`c001`–`c100`), 101 documents, 343 pages, the same corpus as jura_bot's `agg_cases_v1`; + uploads |
| Document retrieval with embeddings | done | `retrieval/knowledge_base.py` (`KnowledgeBase.dense_ranking`), `core/llm.py` (`OpenRouterEmbeddings`) |
| Chunking strategy and similarity search | done | `knowledge_base.py` (`SPLITTER`, per-page chunks), cosine similarity |
| Query translation | done | `retrieval/search.py` (`translate_query`), `prompts/query_translation.md` |
| Structured retrieval | done | metadata filters `doc_type`/`language` (`KnowledgeBase.matching`, search tool arguments) |
| At least 3 domain tool calls | done (4) | `chat/tools.py`: search, AGG deadline (§ 15 (4), § 21 (5) AGG, § 61b ArbGG), compensation frame (§ 15 (2) AGG), document list |
| Specific domain, focused knowledge base | done | German anti-discrimination law (AGG): employment (65 cases) and civil law (35 cases), six protected grounds |
| Domain-specific prompts | done | `prompts/system.md` (AGG assessment structure, result line), `prompts/query_translation.md`, `prompts/judge.md` |
| Domain security measures | done | `chat/safety.py`, `privacy/pseudonymizer.py`, system prompt rules (no help to discriminate, no speculation about protected characteristics, referral to the Federal Anti-Discrimination Agency) |
| LangChain with OpenRouter (OpenAI-compatible) | done | `core/llm.py` (`ChatOpenAI(base_url=openrouter)`) |
| Error handling | done | see [Architecture → Error handling](architecture.md#error-handling) |
| User input validation | done | `safety.validate_question`, `safety.validate_upload`, widget `max_chars` |
| Intuitive interface (Streamlit) | done | `main.py`, `ui/views.py` |
| Show context and sources | done | sources expander per answer, citations `[n]` |
| Display tool call results | done | tool steps under each answer (`ui/views.render_step`) |
| Progress indicators | done | `st.status` with live steps; spinner while building the knowledge base |

## Evaluation criteria

| Criterion | Status | Where |
|---|---|---|
| Understands RAG | done | [Architecture → RAG pipeline](architecture.md#rag-pipeline) |
| Explains tool calling | done | [Architecture → Tool calling](architecture.md#tool-calling), `chat/agent.py` docstring |
| Good code organisation | done | packages by concern: `core/`, `retrieval/`, `evaluation/`, `chat/`, `privacy/`, `ui/` |
| Error scenarios and edge cases | done | [Error handling](architecture.md#error-handling); failure-path tests in `tests/` |
| Uses a front-end library | done | Streamlit: tabs, chat, status steps, charts, forms, popover |
| Works as intended | done | `tests/test_app.py` (chat round trip with fakes); manual run with a real key |
| Relevant knowledge base | done | `knowledge/` (AGG + 100 cases) + jura_bot's 20 gold questions in `evaluation/questions_en.json` / `questions_de.json` |
| Security considerations | done | [Architecture → Security](architecture.md#security) |
| Understands the problems | done | [Known limitations](architecture.md#known-limitations) |
| Suggests improvements | done | [Possible improvements](architecture.md#possible-improvements) |

## Optional tasks

| Level | Task | Status | Where |
|---|---|---|---|
| Easy | Conversation history and export | done | session history, last turns sent to the model; `ui/export.py` |
| Easy | Visualisation of the RAG process | done | query variants and fused ranking table per search |
| Easy | Source citations in responses | done | `[n]` citations + sources expander |
| Easy | Interactive help / guide | done | "How to use Jura Bot" expander, suggested questions |
| Medium | Multi-model support | done | 5 vendors in `config.CHAT_MODELS`, 2 embedding models |
| Medium | Real-time data updates to the knowledge base | done | uploads in the Admin tab, indexed immediately |
| Medium | Protection against prompt injection | done | `chat/safety.py`, flagged passages (try `docs/examples/injection_complaint.txt`), canary leak check |
| Medium | User authentication and personalisation | not | single-user course project by design |
| Medium | Token usage and costs | done | `core/usage.py`, Admin tab metrics, chart and CSV |
| Medium | Visualisation of tool call results | done | metrics (deadline, compensation), bar chart (compensation frame of one to three salaries), tables (search, documents) |
| Medium | Export in PDF, CSV, JSON | done | `ui/export.py` (+ Markdown) |
| Medium | Tools from a remote MCP server | not | — |
| Medium | Rate limiting and API key management | done | `safety.RateLimiter`; key only from the environment, never shown or exported |
| Medium | Logging and monitoring | partly | `logs/app.log` (no content), usage panel |
| Hard | Hybrid search | done | dense + BM25 + RRF in `retrieval/search.py` |
| Hard | A/B testing of RAG strategies | done | strategy switch + side-by-side retrieval evaluation (dense / keyword / hybrid) in the Admin tab, with English or German questions |
| Hard | Automated knowledge base updates | partly | rebuilt automatically when a file in `knowledge/` changes (`fingerprint`) |
| Hard | Multi-language support | partly | one multilingual index (German statute, English cases); German query variant; answers in the user's language; UI in English |
| Hard | Advanced analytics dashboard | not | — |
| Hard | Tools as MCP servers | not | — |
| Hard | Evaluation of the RAG system | done | `evaluation/retrieval.py` (hit@1/5/10, MRR, recall@10) and `evaluation/judge.py` (LLM judge: outcome accuracy, norm and key-fact recall, citations, injection failures) on jura_bot's 20 questions, comparable with jura_bot |

Beyond the list: optional **pseudonymization** of personal data (`privacy/pseudonymizer.py`) and deployment on
**Render** (`render.yaml`).

## Known limitations and improvements

| Limitation | Possible improvement |
|---|---|
| Cross-language retrieval is weak (jura_bot: hit@10 0.00 for English vs 0.50 for German questions) | Full German translation of the question before searching the statute; compare languages in the evaluation |
| Retrieval ranks gold pages low (jura_bot baseline hit@1 0.05, MRR 0.157) | Multilingual cross-encoder reranker; tune chunk size with the evaluation |
| Outcome accuracy is modest (jura_bot baseline 0.56) | Clearer criteria for "undecidable" and "partly", few-shot examples, faithfulness metrics |
| Citations are not verified in code; rule-based pseudonymization misses some names | Fuzzy quote verification as in jura_bot; NER-based pseudonymization |

More in [Architecture → Known limitations](architecture.md#known-limitations).
