import pytest

from raglab_evals.cases import load_retrieval_cases, load_router_cases
from raglab_evals.metrics import first_relevant_rank, recall_at_k, reciprocal_rank


def test_first_relevant_rank_is_one_based() -> None:
    assert first_relevant_rank(["a", "b", "c"], {"b"}) == 2
    assert first_relevant_rank(["a"], {"z"}) is None


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 1.0), (5, 1.0)])
def test_recall_at_k(k: int, expected: float) -> None:
    assert recall_at_k(["a", "b", "c"], {"b"}, k) == expected


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_case_files_parse() -> None:
    assert load_retrieval_cases()
    assert load_router_cases()
