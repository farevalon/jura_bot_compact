# Contributing

1. Set up: `uv sync`, then `uv run pre-commit install`.
2. Work on a branch (`feature/…`, `fix/…`, `docs/…`); never commit to `main`.
3. Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `type(scope): subject` with an
   imperative subject under about 72 characters, e.g. `feat(retrieval): add hybrid search`. Types: `feat`, `fix`,
   `docs`, `refactor`, `test`, `chore`, `ci`, `build`, `perf`, `style`. The `commit-msg` hook checks this.
4. Before a pull request: `uv run pre-commit run --all-files` (the same checks as CI), and update
   `.gitignore`, `CLAUDE.md`, `README.md`, the docs and `CHANGELOG.md` (with the PR's LLM usage).
5. Never commit `.env`, uploads, logs or exported conversations.

Details: [docs/development.md](docs/development.md).
