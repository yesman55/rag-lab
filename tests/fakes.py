from collections.abc import Iterable
from pathlib import Path

from anthropic.types.beta import (
    BetaMessage,
    BetaMessageParam,
    BetaTextBlock,
    BetaToolParam,
    BetaToolUseBlock,
    BetaUsage,
)

from raglab.index.embedder import HashingEmbedder
from raglab.index.ingest import Retriever, build_store

CORPUS = Path(__file__).resolve().parents[1] / "content" / "corpus"


def text_block(text: str) -> BetaTextBlock:
    return BetaTextBlock.model_construct(type="text", text=text, citations=None)


def tool_use_block(
    name: str, tool_input: dict[str, object], id: str = "toolu_1"
) -> BetaToolUseBlock:
    return BetaToolUseBlock.model_construct(type="tool_use", id=id, name=name, input=tool_input)


def message(
    content: Iterable[BetaTextBlock | BetaToolUseBlock], stop_reason: str = "end_turn"
) -> BetaMessage:
    # model_construct skips validation so tests don't depend on every field newer SDKs add.
    return BetaMessage.model_construct(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-opus-5-5",
        content=list(content),
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=BetaUsage.model_construct(input_tokens=10, output_tokens=5),
    )


class FakeClient:
    """Replays scripted responses and records every request it receives."""

    def __init__(self, responses: list[BetaMessage]) -> None:
        self._responses = list(responses)
        self.requests: list[tuple[str, list[BetaMessageParam], list[BetaToolParam]]] = []

    def create(
        self, *, system: str, messages: list[BetaMessageParam], tools: list[BetaToolParam]
    ) -> BetaMessage:
        self.requests.append((system, list(messages), list(tools)))
        return self._responses.pop(0)


def corpus_retriever() -> Retriever:
    embedder = HashingEmbedder(1024)
    return Retriever(build_store(CORPUS, embedder, 800, 120), embedder)
