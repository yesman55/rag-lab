from fakes import corpus_retriever
from raglab.tools.knowledge_base import SearchKnowledgeBase


def test_returns_passages_with_citations() -> None:
    tool = SearchKnowledgeBase(corpus_retriever(), top_k=3)
    output = tool.run({"query": "mean reciprocal rank"})
    assert not output.is_error
    assert '<passage id="evaluation#' in output.content
    assert output.citations[0].source == "evaluation"


def test_rejects_missing_query() -> None:
    output = SearchKnowledgeBase(corpus_retriever(), top_k=3).run({"query": "  "})
    assert output.is_error
    assert output.citations == []


def test_definition_is_strict() -> None:
    definition = SearchKnowledgeBase(corpus_retriever(), top_k=3).definition()
    assert definition.get("strict") is True
