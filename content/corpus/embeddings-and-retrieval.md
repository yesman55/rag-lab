# Embeddings and retrieval

An embedding maps text to a vector so that texts with similar meaning land close together. Retrieval then becomes a nearest-neighbour search: embed the question and return the chunks whose vectors are most similar.

## Similarity and top-k

Cosine similarity compares the angle between two vectors. If every vector is normalized to unit length, cosine similarity is just a dot product, which is why RAG Lab normalizes vectors when it creates them. The retriever returns the top k chunks by score; RAG Lab uses k = 4 by default.

Raising k improves the chance that the right passage is included, which is measured as recall, but adds noise and prompt length. Lowering k does the opposite.

## Lexical versus semantic

RAG Lab ships with a hashing embedder: it counts words and word pairs and hashes them into a fixed-size vector. It needs no model download or API key, which makes it fast and deterministic for tests, but it is lexical. It matches shared words, not shared meaning, so a question that uses different vocabulary from the document can miss.

A semantic embedding model captures meaning and handles paraphrase much better. The embedder sits behind a small interface so a semantic model can be swapped in and compared using the retrieval evals.

## Vector stores

For a few thousand chunks, an in-memory matrix and a single matrix multiplication are plenty. Larger collections use a vector database or an approximate nearest-neighbour index, which trades a little accuracy for much faster search.
