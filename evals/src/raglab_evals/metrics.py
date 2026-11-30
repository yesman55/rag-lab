from collections.abc import Sequence


def first_relevant_rank(retrieved: Sequence[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant item, or None if none was retrieved."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return rank
    return None


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    rank = first_relevant_rank(retrieved[:k], relevant)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    rank = first_relevant_rank(retrieved, relevant)
    return 1.0 / rank if rank is not None else 0.0
