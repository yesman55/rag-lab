# Architecture

One chat turn flows through these layers:

```mermaid
flowchart LR
  req[ChatRequest] --> router
  router -- small talk --> direct[agent, no tools]
  router -- question --> agent[agent + search_knowledge_base]
  agent <--> tool[tools/knowledge_base]
  tool --> retriever[index: embed + vector search]
  agent --> safety[safety/grounding]
  direct --> resp[ChatResponse]
  safety --> resp
```

| Layer | Module | Responsibility |
|---|---|---|
| Contract | `contract.py` | Request/response models shared by the API, CLI and evals |
| Router | `router/` | Decide whether a turn needs retrieval (rule-based, free, testable) |
| Prompts | `prompts/` | System prompt per route; formatting of retrieved passages |
| Agent | `agent/runner.py` | Manual tool-use loop with refusal, pause and max-turn handling |
| Tools | `tools/` | Tool protocol and the knowledge-base search tool |
| Index | `index/` | Chunking, embedding, vector store, ingest |
| Client | `clients/claude.py` | The only module that talks to the Anthropic API |
| Safety | `safety/` | Post-generation checks: citations must point at retrieved passages |
| Pipeline | `pipeline.py` | Wires the layers together for one turn |
| Handler | `handler.py` | FastAPI app |

## Design choices

- **The model decides when to search.** Retrieval is a tool, so the model can skip it, search once, or refine its query.
- **Everything except the client is testable offline.** `MessagesClient` is a protocol; tests use a scripted fake.
- **Evals are split from tests.** Tests check behaviour; evals measure quality against thresholds and gate CI.
- **The embedder is swappable.** The default hashing embedder is lexical and deterministic. A semantic model can be dropped in behind `Embedder` and compared with `raglab_evals.run`.
