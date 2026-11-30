from fastapi.testclient import TestClient

from fakes import FakeClient, corpus_retriever, message, text_block, tool_use_block
from raglab.config import Settings
from raglab.contract import ChatRequest
from raglab.handler import create_app
from raglab.pipeline import Pipeline


def _pipeline(client: FakeClient) -> Pipeline:
    return Pipeline(Settings(), client, corpus_retriever())


def test_retrieve_route_is_grounded_when_citing_retrieved_chunks() -> None:
    retriever = corpus_retriever()
    chunk_id = retriever.search("mean reciprocal rank", 1)[0].chunk.id
    client = FakeClient(
        [
            message(
                [tool_use_block("search_knowledge_base", {"query": "mean reciprocal rank"})],
                "tool_use",
            ),
            message([text_block(f"MRR rewards early hits [{chunk_id}].")]),
        ]
    )
    response = _pipeline(client).run(ChatRequest(message="What is mean reciprocal rank?"))

    assert response.route == "retrieve"
    assert response.grounded is True
    assert [c.chunk_id for c in response.citations] == [chunk_id]
    system, _, tools = client.requests[0]
    assert "search_knowledge_base" in system
    assert [t["name"] for t in tools] == ["search_knowledge_base"]


def test_direct_route_offers_no_tools() -> None:
    client = FakeClient([message([text_block("Hi there!")])])
    response = _pipeline(client).run(ChatRequest(message="hello"))
    assert response.route == "direct"
    assert response.grounded is None
    assert client.requests[0][2] == []


def test_uncited_answer_is_flagged() -> None:
    client = FakeClient([message([text_block("Something unsupported.")])])
    response = _pipeline(client).run(ChatRequest(message="Explain chunking"))
    assert response.grounded is False


def test_http_chat_endpoint() -> None:
    client = FakeClient([message([text_block("Hello!")])])
    http = TestClient(create_app(_pipeline(client)))
    assert http.get("/health").json() == {"status": "ok"}
    body = http.post("/chat", json={"message": "hi"}).json()
    assert body["answer"] == "Hello!"
    assert body["route"] == "direct"
