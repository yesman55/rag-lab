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

## Project structure

```
rag-lab/
├── content/corpus/        Markdown documents the chatbot answers from
├── src/raglab/
│   ├── pipeline.py        One chat turn: route → agent → grounding check
│   ├── handler.py         FastAPI app (POST /chat, GET /health)
│   ├── contract.py        Request/response models shared by the API, CLI and evals
│   ├── config.py          Settings, read from RAGLAB_* environment variables
│   ├── router/            Decides whether a message needs retrieval or is small talk
│   ├── agent/             Tool-use loop: call the model, run requested tools, repeat
│   ├── tools/             Tool interface and the knowledge-base search tool
│   ├── index/             Chunking, embedding, vector store and ingestion
│   ├── prompts/           System prompts and formatting of retrieved passages
│   ├── safety/            Post-answer checks: citations must match retrieved passages
│   └── clients/           The only code that calls the model API
├── evals/                 Offline retrieval and routing evals with pass/fail thresholds
├── tests/                 Unit tests, mirroring src/; a scripted fake replaces the model
├── scripts/               ingest.py, chat.py (terminal chat), run_local.sh (HTTP server)
├── docs/architecture.md   Request flow diagram and design choices
└── .github/workflows/     CI: lint, type-check, tests and the eval gate
```

A question flows through the layers like this:

1. **Router** classifies the message. Small talk goes straight to the model with no tools; anything else takes the retrieval path.
2. **Agent** calls the model with the knowledge-base search tool. The model decides what to search for and can search more than once before answering.
3. **Index** serves each search: the query is embedded and matched against the stored chunks, and the top passages go back to the model with ids it can cite.
4. **Safety** checks the final answer: every `[chunk-id]` citation must point at a passage that was actually retrieved, or the answer is flagged as ungrounded.

Each layer is a small module with a narrow interface, so you can swap one out (a semantic embedder, an LLM-based router, a different vector store) and measure the effect with the evals. See [docs/architecture.md](docs/architecture.md) for the diagram and design choices.
