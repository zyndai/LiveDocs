# Repository Guidelines

## Project Structure & Module Organization

LiveDocs is a Python 3.12+ application that answers questions using indexed source code and Markdown documentation.

- `livedocs/ingest/`: code walking, tree-sitter chunking, call graphs, embeddings, and Qdrant indexing.
- `livedocs/query/`: retrieval, LLM providers, citations, and FastAPI JSON/SSE endpoints.
- `livedocs/dashboard/`: dashboard routes; `templates/` and `static/` hold its Jinja2/HTMX views and CSS.
- `livedocs/config.py` defines defaults; `settings.py` manages runtime settings. `build.py`, `jobs.py`, and `sources.py` coordinate ingestion.
- `scripts/`: CLI entry points; `web/demo.html`: standalone chat demo.
- `code/`, `docs/`, and `tmp/`: ignored input corpora and generated artifacts, not application source.

## Build, Test, and Development Commands

Run commands from the repository root in an activated virtual environment:

- `pip install -r requirements.txt`: install dependencies.
- `docker compose up -d qdrant`: start the vector database. The other Compose services are currently commented out.
- `uvicorn livedocs.query.app:app --reload --port 8002`: start the API and dashboard; configure providers at `/dashboard/settings`.
- `python scripts/build.py`: index both corpora; `--code` or `--docs` selects one, and `--resume` resumes checkpoints. Builds write to Qdrant and can replace existing indexes; use development data.
- `python scripts/check_models.py`: diagnose Gemini model access; requires credentials.

## Coding Style & Naming Conventions

Follow existing Python style: four-space indentation, `snake_case` functions/modules, `PascalCase` classes, and `UPPER_SNAKE_CASE` constants. Use module docstrings, focused helpers, and type annotations for new interfaces. Keep ingestion logic separate from request handling and provider implementations. No formatter or linter is configured; avoid unrelated formatting changes.

## Testing Guidelines

No automated test suite, test runner, or coverage threshold is currently configured. Validate relevant changes with a small code/Markdown corpus, then check `/health`, `/ask`, and `/ask/stream`. Verify citation paths and line numbers, SSE events, and affected dashboard screens. Record commands and outcomes in the PR. If adding automated tests, place them under `tests/` with `test_*.py` names and document their runner.

## Commit & Pull Request Guidelines

History uses prefixes such as `feat:`, `fix:`, `refactor:`, and `docs:` followed by concise descriptions. Keep commits focused. PRs should explain behavior changes, link related issues, report validation, and include screenshots for dashboard changes. Describe configuration or reindexing requirements.

## Security & Configuration

Use `.env.example` as the environment template. Never commit `.env`, API keys, `config/settings.json`, or private indexed content. Keep generated indexes and checkpoints in ignored locations.
