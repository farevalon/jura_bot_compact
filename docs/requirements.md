# Requirements map

Status of each course requirement, evaluation criterion and optional task, with the place in the code.

## Core requirements

| Requirement | Status | Where |
|---|---|---|
| Knowledge base for the domain | done | `knowledge/` (5 fictitious legal documents, DE/EN) + uploads |
| Document retrieval with embeddings | done | `retrieval/knowledge_base.py` (`KnowledgeBase.dense_ranking`), `core/llm.py` (`OpenRouterEmbeddings`) |
| Chunking strategy and similarity search | done | `knowledge_base.py` (`SPLITTER`, per-page chunks), cosine similarity |
| Query translation | done | `retrieval/search.py` (`translate_query`), `prompts/query_translation.md` |
| Structured retrieval | done | metadata filters `doc_type`/`language` (`KnowledgeBase.matching`, search tool arguments) |
| At least 3 domain tool calls | done (4) | `chat/tools.py` |
| Specific domain, focused knowledge base | done | legal research on statutes, judgments, contracts, guidelines |
| Domain-specific prompts | done | `prompts/system.md` |
| Domain security measures | done | `chat/safety.py`, `privacy/pseudonymizer.py`, system prompt rules |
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
| Good code organisation | done | packages by concern: `core/`, `retrieval/`, `chat/`, `privacy/`, `ui/` |
| Error scenarios and edge cases | done | [Error handling](architecture.md#error-handling); failure-path tests in `tests/` |
| Uses a front-end library | done | Streamlit: tabs, chat, status steps, charts, forms, popover |
| Works as intended | done | `tests/test_app.py` (chat round trip with fakes); manual run with a real key |
| Relevant knowledge base | done | `knowledge/` + gold questions in `knowledge/manifest.json` |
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
| Medium | Protection against prompt injection | done | `chat/safety.py`, flagged passages, canary leak check |
| Medium | User authentication and personalisation | not | single-user course project by design |
| Medium | Token usage and costs | done | `core/usage.py`, Admin tab metrics, chart and CSV |
| Medium | Visualisation of tool call results | done | metrics (deadline), bar chart (interest), tables (search, documents) |
| Medium | Export in PDF, CSV, JSON | done | `ui/export.py` (+ Markdown) |
| Medium | Tools from a remote MCP server | not | — |
| Medium | Rate limiting and API key management | done | `safety.RateLimiter`; key only from the environment, never shown or exported |
| Medium | Logging and monitoring | partly | `logs/app.log` (no content), usage panel |
| Hard | Hybrid search | done | dense + BM25 + RRF in `retrieval/search.py` |
| Hard | A/B testing of RAG strategies | done | strategy switch + side-by-side evaluation in the Admin tab |
| Hard | Automated knowledge base updates | partly | rebuilt automatically when a file in `knowledge/` changes (`fingerprint`) |
| Hard | Multi-language support | partly | DE/EN documents and answers; cross-language query variants; UI in English |
| Hard | Advanced analytics dashboard | not | — |
| Hard | Tools as MCP servers | not | — |
| Hard | Evaluation of the RAG system | done | `retrieval/evaluation.py`: hit rate, MRR, recall on gold pages |

Beyond the list: optional **pseudonymization** of personal data (`privacy/pseudonymizer.py`) and deployment on
**Render** (`render.yaml`).
