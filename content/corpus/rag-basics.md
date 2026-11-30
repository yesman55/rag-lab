# Retrieval-augmented generation

Retrieval-augmented generation (RAG) answers a question by first finding relevant passages in a document collection and then asking a language model to answer using those passages. The model's general knowledge is supplemented, and often constrained, by text the application controls.

## Why use RAG

A model only knows what was in its training data. RAG lets an application answer from private, recent or very specific documents without retraining the model. It also makes answers auditable: each claim can point back to the passage it came from.

RAG is not free. Every answer depends on retrieval quality, and a model given the wrong passages will often produce a confident wrong answer. Most of the engineering work in a RAG system goes into measuring and improving retrieval.

## Pipeline stages

A typical pipeline has two phases. Indexing happens ahead of time: load documents, split them into chunks, turn each chunk into a vector and store the vectors. Answering happens per question: turn the question into a vector, find the nearest chunks, put them in the prompt and generate an answer.

In RAG Lab the answering phase is driven by the model itself. Instead of always retrieving once, the model is given a search tool and decides when to search and whether to search again with a better query. This pattern is often called agentic RAG.
