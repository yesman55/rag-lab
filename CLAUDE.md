# RAG Lab

Python 3.13, managed with uv. See README.md for commands and docs/architecture.md for the layer map.

- Run `uv run ruff check`, `uv run ruff format --check`, `uv run pyright` and `uv run pytest` before finishing a change. Pyright runs in strict mode.
- Only `src/raglab/clients/claude.py` calls the Anthropic API. Everything else takes a `MessagesClient` so it stays testable with `tests/fakes.py`.
- Tests never call the API. Retrieval or routing changes should keep `uv run python -m raglab_evals.run --gate` passing; add eval cases when you add corpus content.
- Absolute imports only (`from raglab...`).
