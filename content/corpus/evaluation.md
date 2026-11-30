# Evaluating a RAG system

Evaluation turns "the answers seem better" into numbers that can catch regressions. It is worth splitting into retrieval quality and answer quality, because they fail for different reasons and are fixed in different places.

## Retrieval metrics

Retrieval evals need a set of questions, each labelled with the documents that should be found. Recall at k is the fraction of questions where a relevant document appears in the top k results. Mean reciprocal rank (MRR) rewards putting the relevant document near the top: a hit at rank 1 scores 1, at rank 2 scores 0.5, and so on.

These metrics need no model calls, so they are cheap enough to run on every change. RAG Lab runs them in CI and fails the build if they drop below a threshold.

## Answer quality

Answer evals check what the model actually says. Simple checks are deterministic: does the answer cite at least one passage, and do all its citations point at retrieved passages? Richer checks use a second model as a judge with a rubric, which costs money and needs its own validation.

## Routing evals

If a router decides whether to retrieve at all, it needs its own labelled cases. A router that wrongly treats a real question as small talk silently skips retrieval, and the answer quality metrics will not show why.
