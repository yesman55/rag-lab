"""Offline evals: retrieval quality and routing accuracy. No model calls, so they run in CI.

uv run python -m raglab_evals.run            # report
uv run python -m raglab_evals.run --gate     # exit 1 if below thresholds
"""

import argparse
import sys
from dataclasses import dataclass

from raglab.config import Settings
from raglab.index.embedder import HashingEmbedder
from raglab.index.ingest import Retriever, build_store
from raglab.router.classify import classify
from raglab_evals.cases import load_retrieval_cases, load_router_cases
from raglab_evals.metrics import recall_at_k, reciprocal_rank

THRESHOLDS = {"recall@k": 0.8, "mrr": 0.6, "router_accuracy": 0.9}


@dataclass
class Report:
    recall: float
    mrr: float
    router_accuracy: float
    misses: list[str]

    def scores(self) -> dict[str, float]:
        return {"recall@k": self.recall, "mrr": self.mrr, "router_accuracy": self.router_accuracy}


def evaluate(settings: Settings) -> Report:
    embedder = HashingEmbedder(settings.embedding_dim)
    store = build_store(settings.corpus_dir, embedder, settings.chunk_size, settings.chunk_overlap)
    retriever = Retriever(store, embedder)

    retrieval_cases = load_retrieval_cases()
    recalls: list[float] = []
    ranks: list[float] = []
    misses: list[str] = []
    for case in retrieval_cases:
        # Score at document level: several chunks from one source count as one result.
        sources = list(dict.fromkeys(h.chunk.source for h in retriever.search(case.question, 20)))
        relevant = set(case.relevant_sources)
        recall = recall_at_k(sources, relevant, settings.top_k)
        recalls.append(recall)
        ranks.append(reciprocal_rank(sources, relevant))
        if recall == 0:
            misses.append(f"retrieval: {case.question!r} -> {sources[: settings.top_k]}")

    router_cases = load_router_cases()
    correct = 0
    for case in router_cases:
        got = classify(case.message).route
        correct += got == case.route
        if got != case.route:
            misses.append(f"router: {case.message!r} expected {case.route}, got {got}")

    return Report(
        recall=sum(recalls) / len(recalls),
        mrr=sum(ranks) / len(ranks),
        router_accuracy=correct / len(router_cases),
        misses=misses,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gate", action="store_true", help="exit 1 if any score is below threshold"
    )
    args = parser.parse_args()

    report = evaluate(Settings.from_env())
    failed = False
    for name, score in report.scores().items():
        ok = score >= THRESHOLDS[name]
        failed |= not ok
        print(
            f"{name:<16} {score:.3f}  (threshold {THRESHOLDS[name]:.2f}) {'ok' if ok else 'FAIL'}"
        )
    for miss in report.misses:
        print(f"  miss  {miss}")
    return 1 if args.gate and failed else 0


if __name__ == "__main__":
    sys.exit(main())
