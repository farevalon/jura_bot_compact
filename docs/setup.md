# Setup and deployment

## Local setup

Requirements: [uv](https://docs.astral.sh/uv/) and an [OpenRouter API key](https://openrouter.ai/keys).
uv installs Python 3.12 and all dependencies from `uv.lock`.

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
| Models, chunk size, limits, rate limit | `src/jura_bot_compact/core/config.py` |
| Prompts | `prompts/system.md`, `prompts/query_translation.md` |
| Knowledge base | TXT and PDF files in `knowledge/`, document types in `knowledge/manifest.json` |
| Streamlit options | `.streamlit/config.toml` (no usage statistics, 5 MB uploads) |

Adding a file to `knowledge/` (or uploading one in the Admin tab) rebuilds the knowledge base on the next
interaction: the cache key includes every file's modification time.

## Deploy on Render

The repository contains a [Render blueprint](https://render.com/docs/blueprint-spec), `render.yaml`.

1. Push the repository to GitHub.
2. In the Render dashboard choose **New → Blueprint** and select the repository.
3. Enter `OPENROUTER_API_KEY` when Render asks for it (the blueprint marks it `sync: false`).
4. Render builds with `uv sync --frozen --no-dev` and starts
   `streamlit run main.py --server.port $PORT --server.address 0.0.0.0`.

!!! note "Things to know on Render"
    - The free plan sleeps after inactivity; the first request then takes about a minute.
    - Its disk is ephemeral: uploads in `knowledge/uploads/` and logs are lost on redeploy or restart.
      Commit permanent documents to `knowledge/` instead.
    - The app has no login. Anyone with the URL can use your API key's credit, limited by the rate limit
      (30 questions per hour, `RATE_LIMIT` in `config.py`). Set a credit limit on the key at openrouter.ai.

## Documentation site

```bash
uvx --with-requirements docs/requirements.txt mkdocs serve          # preview on http://127.0.0.1:8000
uvx --with-requirements docs/requirements.txt mkdocs build --strict
```

`.github/workflows/pages.yml` publishes the site on pushes to `main`. One-time repository setting:
**Settings → Pages → Source: GitHub Actions**.
