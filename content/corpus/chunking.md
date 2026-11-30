# Chunking documents

Chunking splits long documents into passages small enough to embed and to fit several of them in a prompt. The chunk is the unit of retrieval, so its size shapes everything downstream.

## Chunk size trade-offs

Small chunks are precise: a search hit points at exactly the sentence that matters. But a small chunk can lose the context needed to understand it, such as which product or section it refers to. Large chunks keep context but dilute the embedding with unrelated text and use more of the prompt per hit.

RAG Lab uses windows of roughly 800 characters as a middle ground. Splitting first by markdown heading keeps each chunk inside a single topic.

## Overlap

Consecutive chunks share a short overlap, around 120 characters in RAG Lab. Without overlap, a fact that straddles a boundary can end up half in one chunk and half in the next, and neither chunk matches a query about it well. Overlap costs a little storage and some duplicated text in prompts.

## Chunk ids

Each chunk gets a stable id made from its source document and position, such as chunking#2. The model cites these ids, and the grounding check uses them to confirm a citation refers to a passage that was actually retrieved.
