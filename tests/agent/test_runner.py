from fakes import FakeClient, corpus_retriever, message, text_block, tool_use_block
from raglab.agent.runner import REFUSAL_MESSAGE, run_agent
from raglab.tools.knowledge_base import SearchKnowledgeBase


def test_runs_tool_then_returns_final_text() -> None:
    client = FakeClient(
        [
            message([tool_use_block("search_knowledge_base", {"query": "overlap"})], "tool_use"),
            message([text_block("Overlap keeps facts intact [chunking#2].")]),
        ]
    )
    tool = SearchKnowledgeBase(corpus_retriever(), top_k=2)
    result = run_agent(client, "sys", [{"role": "user", "content": "q"}], [tool], max_turns=4)

    assert result.text == "Overlap keeps facts intact [chunking#2]."
    assert result.tool_calls == 1
    assert result.citations
    assert result.usage.input_tokens == 20
    # Second request carries the assistant tool call and the tool result.
    _, history, _ = client.requests[1]
    assert [m["role"] for m in history] == ["user", "assistant", "user"]


def test_unknown_tool_returns_error_result() -> None:
    client = FakeClient(
        [
            message([tool_use_block("nope", {})], "tool_use"),
            message([text_block("done")]),
        ]
    )
    run_agent(client, "sys", [{"role": "user", "content": "q"}], [], max_turns=4)
    _, history, _ = client.requests[1]
    results = history[-1].get("content")
    assert isinstance(results, list)
    assert results[0].get("is_error") is True  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]


def test_refusal_short_circuits() -> None:
    client = FakeClient([message([], "refusal")])
    result = run_agent(client, "sys", [{"role": "user", "content": "q"}], [], max_turns=4)
    assert result.refused
    assert result.text == REFUSAL_MESSAGE


def test_stops_at_max_turns() -> None:
    loop = message([tool_use_block("search_knowledge_base", {"query": "x"})], "tool_use")
    client = FakeClient([loop, loop])
    tool = SearchKnowledgeBase(corpus_retriever(), top_k=1)
    result = run_agent(client, "sys", [{"role": "user", "content": "q"}], [tool], max_turns=2)
    assert "ran out of steps" in result.text
    assert len(client.requests) == 2
