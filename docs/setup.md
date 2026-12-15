# Setup and deployment

## Local setup

Requirements: [uv](https://docs.astral.sh/uv/) and an [OpenRouter API key](https://openrouter.ai/keys).
uv installs Python 3.12 and all dependencies from `uv.lock`. The app is cloud-first: chat and embeddings
always go through OpenRouter, so a local run behaves exactly like the deployment on Render.

```bash
git clone https://github.com/farevalon/jura_bot_compact.git
cd jura_bot_compact
uv sync                          # app + dev tools
cp .env.example .env             # then set OPENROUTER_API_KEY
uv run streamlit run main.py     # http://localhost:8501
```

The first start embeds the default knowledge base: the AGG, the 100 case notes and the ArbGG, SBGG and LADG NRW
(`DEFAULT_LAWS` in `config.py`), 1,229 chunks, about a tenth of the time and cost of all laws. The other laws
are switched on in *Settings → Knowledge base*; with all of them the knowledge base has 11,797 chunks (about 1
million tokens, about 98 s and $0.025 with `text-embedding-3-small`). The vectors are kept in
`data/embeddings/`, so later starts and switching a law on again only embed chunks that are new or changed.

The VS Code workspace needs nothing special: select `.venv` as the interpreter.

## Configuration

| Setting | Where |
|---|---|
| `OPENROUTER_API_KEY` | `.env` or the host's environment (never committed, never exported) |
| Models, chunk size, limits (case text, matches shown, context passages), rate limit | `src/jura_bot_compact/core/config.py` |
| Judge model for the answer evaluation | `JUDGE_MODEL`, `FALLBACK_JUDGE_MODEL` in `config.py` |
| Retrieval strategies and system prompts offered in Settings | `STRATEGIES` (hybrid, vector, keyword, no RAG), `SYSTEM_PROMPTS`, `NO_RAG_PROMPT` in `config.py` |
| Laws on by default | `DEFAULT_LAWS` in `config.py` (file names in `knowledge/laws/`); the others are opt-in in *Settings → Knowledge base* |
| Prompts | `prompts/system.md` (full rules), `prompts/system_structured.md` (structured: tone and guardrails), `prompts/system_minimal.md`, `prompts/system_no_rag.md`, `prompts/query_translation.md`, `prompts/judge.md`, `prompts/behaviour_judge.md` |
| Knowledge base | TXT and PDF files in `knowledge/` (`agg.txt` + `c001.txt`–`c100.txt`, jura_bot's corpus), document types and languages in `knowledge/manifest.json`; nine related laws in `knowledge/laws/` (`LAWS_DIR`, own `manifest.json`); added cases and laws in `knowledge/uploads/` (gitignored) |
| Embedding cache | `data/embeddings/<model>.npz` (`EMBEDDING_CACHE_DIR`, gitignored), one file per embedding model |
| Saved sessions | JSON files in `sessions/` (gitignored, original text) |
| Evaluation questions | `evaluation/questions_en.json`, `evaluation/questions_de.json` (not part of the knowledge base); system prompt behaviour checks in `evaluation/prompt_checks.json` |
| Streamlit options | `.streamlit/config.toml` (no usage statistics, 5 MB uploads) |

Adding a file to `knowledge/` or `knowledge/laws/`, or changing the law selection, rebuilds the knowledge base
on the next interaction: the cache key includes every file's modification time and the laws switched off. Only
one knowledge base is kept in memory. A rebuild takes vectors of unchanged chunks from the
embedding cache and embeds only new ones, in batches of 128. Documents added in the app (*Add cases*, *Add a
law*, uploads in *Settings → Knowledge base*) are saved to `knowledge/uploads/` and embedded incrementally:
only the new file is embedded, without a rebuild.

**Updating the shipped laws.** `uv run python scripts/fetch_laws.py` downloads the nine laws again and rewrites
`knowledge/laws/` with its `manifest.json`. The federal laws come from gesetze-im-internet.de (XML), the NRW
laws from recht.nrw.de (HTML). The script lists the URLs; the recht.nrw.de URLs contain the date of the
consolidated version, so check and update them in the script when an NRW law is amended.

*Add a law* is the app's only network access besides OpenRouter (the fetch script is run by hand, not by
the app): it fetches the table of contents and the
chosen law's XML from gesetze-im-internet.de (30 s timeout, zip ≤ 20 MB, ≤ 2.5 million characters).

## Deploy on Render

The repository contains a [Render blueprint](https://render.com/docs/blueprint-spec), `render.yaml`.

1. Push the repository to GitHub.
2. In the Render dashboard choose **New → Blueprint** and select the repository.
3. Enter `OPENROUTER_API_KEY` when Render asks for it (the blueprint marks it `sync: false`).
4. Render builds with `uv sync --frozen --no-dev`, fills the embedding cache with `scripts/warm_cache.py`
   (the default laws; skipped without the key) and starts
   `streamlit run main.py --server.port $PORT --server.address 0.0.0.0`.

!!! note "Things to know on Render"
    - The free plan sleeps after 15 minutes without visitors; the first request then waits until the server
      has started and Python has loaded its libraries (LangChain and the OpenAI SDK alone take about 10 s on a
      laptop, longer on the free plan's small CPU). Only a paid plan, which doesn't sleep, avoids this.
    - Its disk is ephemeral: files the app writes (saved sessions in `sessions/` with their ratings, added
      documents in `knowledge/uploads/`, logs) are lost on redeploy or restart. Export sessions you want to
      keep; commit permanent documents to `knowledge/` instead.
    - Files written during the build stay. The build therefore runs `scripts/warm_cache.py`, which embeds the
      default knowledge base (1,229 chunks, well under a cent) into `data/embeddings/`; after a restart or a
      wake-up the app reads these vectors instead of calling the API. Use `warm_cache.py --all` in the build
      command to include the large laws as well (about $0.025 and 1-2 minutes per deploy). If the service was
      not created from the blueprint, set the build command in the Render dashboard.
    - Memory: the app needs about 180 MB after loading its libraries, about 195 MB with the default laws and
      about 315 MB with all laws, of the free plan's 512 MB; while the selection changes, the old and the new
      knowledge base are briefly both in memory. Switch on only the large laws you need. The law selection is per browser session, so after a
      restart the app starts again with the default laws.
    - Case texts reach the model provider unmasked (pseudonymization is not offered in this version): tell
      users to leave out names.
    - Adding a law needs outbound access to gesetze-im-internet.de.
    - The app has no login. Anyone with the URL can use your API key's credit, limited by the rate limit
      (30 questions per hour, `RATE_LIMIT` in `config.py`). Set a credit limit on the key at openrouter.ai.

## Documentation site

```bash
uvx --with-requirements docs/requirements.txt mkdocs serve          # preview on http://127.0.0.1:8000
uvx --with-requirements docs/requirements.txt mkdocs build --strict
```

`.github/workflows/pages.yml` publishes the site on pushes to `main`. One-time repository setting:
**Settings → Pages → Source: GitHub Actions**.
