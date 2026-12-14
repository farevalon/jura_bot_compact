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

The VS Code workspace needs nothing special: select `.venv` as the interpreter.

## Configuration

| Setting | Where |
|---|---|
| `OPENROUTER_API_KEY` | `.env` or the host's environment (never committed, never exported) |
| Models, chunk size, limits (case text, matches shown, context passages), rate limit | `src/jura_bot_compact/core/config.py` |
| Judge model for the answer evaluation | `JUDGE_MODEL`, `FALLBACK_JUDGE_MODEL` in `config.py` |
| Prompts | `prompts/system.md`, `prompts/query_translation.md`, `prompts/judge.md` |
| Knowledge base | TXT and PDF files in `knowledge/` (`agg.txt` + `c001.txt`–`c100.txt`), document types and languages in `knowledge/manifest.json`; added cases and laws in `knowledge/uploads/` (gitignored) |
| Saved sessions | JSON files in `sessions/` (gitignored, original text) |
| Evaluation questions | `evaluation/questions_en.json`, `evaluation/questions_de.json` (not part of the knowledge base) |
| Streamlit options | `.streamlit/config.toml` (no usage statistics, 5 MB uploads) |

Adding a file to `knowledge/` rebuilds the knowledge base on the next interaction: the cache key includes
every file's modification time. A full build embeds about 640 chunks in batches of 128 (a few requests, well
under a cent). Documents added in the app (*Add cases*, *Add a law*, uploads in the Admin tab) are saved to
`knowledge/uploads/` and embedded incrementally: only the new file is embedded, without a rebuild.

*Add a law* is the app's only network access besides OpenRouter: it fetches the table of contents and the
chosen law's XML from gesetze-im-internet.de (30 s timeout, zip ≤ 20 MB, ≤ 2.5 million characters).

## Deploy on Render

The repository contains a [Render blueprint](https://render.com/docs/blueprint-spec), `render.yaml`.

1. Push the repository to GitHub.
2. In the Render dashboard choose **New → Blueprint** and select the repository.
3. Enter `OPENROUTER_API_KEY` when Render asks for it (the blueprint marks it `sync: false`).
4. Render builds with `uv sync --frozen --no-dev` and starts
   `streamlit run main.py --server.port $PORT --server.address 0.0.0.0`.

!!! note "Things to know on Render"
    - The free plan sleeps after inactivity; the first request then takes about a minute.
    - Its disk is ephemeral: saved sessions in `sessions/`, added documents in `knowledge/uploads/` and logs
      are lost on redeploy or restart. Export sessions you want to keep; commit permanent documents to
      `knowledge/` instead.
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
