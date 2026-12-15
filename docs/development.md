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
| `test_evaluation.py` | judge prompt placeholders, parsing the judge's verdict (clamping, garbage), norm and key-fact string checks, summary, leaks and errors in a run, missing question file, comparison of configurations, behaviour checks, human ratings and agreement |
| `test_chat.py` | each tool and its validation (AGG deadlines, compensation cap), the injection example being flagged, the agent loop (tool use, unknown tool, tool error, step cap, prompt leak), no-RAG tools and prompt, the chosen system prompt, `{laws}` filled with the laws in the knowledge base, safety checks, rate limiter |
| `test_core.py` | placeholders of every prompt (incl. `system_structured`), `prompt_profile` finding the practices, `Settings.prompt`, LLM and embedding factories, missing key, usage tracking, pseudonymization (the module is kept, though the app does not use it now; including the case-note labels), exports |
| `test_assessment.py` | case-note parsing (shipped and free-form, date formats), semantic and keyword matching, query-translation variants, sorting, context passages for the assessment, sessions (round trip, safe ids), adding and removing documents |
| `test_federal_laws.py` | gesetze-im-internet.de with fake HTTP: table of contents (official links only), law search, XML to knowledge-base text, download, rejected input |
| `test_nrw_laws.py` | recht.nrw.de with fake HTTP: sections without footnotes or structure headings, the shared text format, other sites and empty pages refused |
| `test_laws_data.py` | the shipped laws in `knowledge/laws/`: German statutes with sections, labels from their abbreviation, not part of the evaluation corpus |
| `test_themes.py` | the colour themes, incl. the contrast of white text on each accent |
| `test_app.py` | `main.py` end to end with `AppTest`: missing key, the session flow (matching, assessment, follow-up), ratings saved, the No RAG flow, switching the search mode, a blocked injection, the Settings view, switching laws on and off, the system prompt viewer, the evaluations incl. human rating. `kbm.LAWS_DIR` and `config.EMBEDDING_CACHE_DIR` point to temporary folders |

113 tests in all.

Total coverage is about 98 %.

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
