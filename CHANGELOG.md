# Changelog

All notable changes to this project are documented here, in the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, newest first.

## [Unreleased]

### Compact legal RAG assistant (PR pending, not merged)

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
