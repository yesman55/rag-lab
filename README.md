# RAG Lab

A small chatbot for testing retrieval-augmented generation and the usual structure of an LLM application: routing, retrieval as a tool, a tool-use loop, citations with a grounding check, and offline evals.

It answers questions from `content/corpus/`, a handful of notes on RAG and LLM patterns, using a hosted large language model (set with `RAGLAB_MODEL`).

> **Shared for reference.** This repository is public so others can read how the pieces fit together. There is no public hosted demo: every chat turn calls a paid model API, so the live deployment is kept private to keep hosting and API costs under control. To try it, run it locally with your own API key (see below); usage is billed to your account.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export RAGLAB_API_KEY=...           # your model provider API key
uv run python scripts/ingest.py     # build the index (also built on first run)
```

## Use it

```bash
uv run python scripts/chat.py       # terminal chat with route, citations and grounding per answer
./scripts/run_local.sh              # HTTP API: POST /chat {"message": "..."}
```

## Check it

```bash
uv run pytest                       # unit tests, no API calls
uv run python -m raglab_evals.run   # retrieval recall@k / MRR and router accuracy
uv run ruff check && uv run pyright
```

## Configuration

| Variable | Default |
|---|---|
| `RAGLAB_API_KEY` | required |
| `RAGLAB_MODEL` | set in `src/raglab/config.py` |
| `RAGLAB_EFFORT` | `medium` (`low` … `max`) |
| `RAGLAB_TOP_K` | `4` |
| `RAGLAB_CORPUS_DIR` | `content/corpus` |
| `RAGLAB_INDEX_PATH` | `.index/index.json` |

Point `RAGLAB_CORPUS_DIR` at your own markdown files to test retrieval on a different corpus (delete `.index/` to rebuild).

See [docs/architecture.md](docs/architecture.md) for how the pieces fit together.
