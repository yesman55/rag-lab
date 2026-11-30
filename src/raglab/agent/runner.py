from collections.abc import Sequence
from dataclasses import dataclass, field

from anthropic.types.beta import (
    BetaMessage,
    BetaMessageParam,
    BetaTextBlock,
    BetaToolResultBlockParam,
    BetaToolUseBlock,
)

from raglab.clients.claude import MessagesClient
from raglab.contract import Citation, Usage
from raglab.tools.base import Tool

REFUSAL_MESSAGE = "I can't help with that request."


@dataclass
class AgentResult:
    text: str
    stop_reason: str | None
    citations: list[Citation] = field(default_factory=list[Citation])
    tool_calls: int = 0
    refused: bool = False
    usage: Usage = field(default_factory=Usage)


def _text(response: BetaMessage) -> str:
    return "".join(b.text for b in response.content if isinstance(b, BetaTextBlock)).strip()


def run_agent(
    client: MessagesClient,
    system: str,
    messages: list[BetaMessageParam],
    tools: Sequence[Tool],
    max_turns: int,
) -> AgentResult:
    """Manual tool-use loop: call the model, run requested tools, feed results back, repeat."""
    registry = {tool.name: tool for tool in tools}
    definitions = [tool.definition() for tool in tools]
    history = list(messages)
    result = AgentResult(text="", stop_reason=None)

    for _ in range(max_turns):
        response = client.create(system=system, messages=history, tools=definitions)
        result.usage.input_tokens += response.usage.input_tokens
        result.usage.output_tokens += response.usage.output_tokens
        result.stop_reason = response.stop_reason

        # Check before reading content: a pre-output refusal has an empty content list.
        if response.stop_reason == "refusal":
            result.text, result.refused = REFUSAL_MESSAGE, True
            return result

        history.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue

        tool_uses = [b for b in response.content if isinstance(b, BetaToolUseBlock)]
        if response.stop_reason != "tool_use" or not tool_uses:
            result.text = _text(response)
            return result

        # All results go back in one user message; splitting them discourages parallel calls.
        tool_results: list[BetaToolResultBlockParam] = []
        for block in tool_uses:
            result.tool_calls += 1
            tool = registry.get(block.name)
            if tool is None:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: unknown tool {block.name!r}.",
                        "is_error": True,
                    }
                )
                continue
            output = tool.run(block.input)
            result.citations.extend(output.citations)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output.content,
                    "is_error": output.is_error,
                }
            )
        history.append({"role": "user", "content": tool_results})

    result.text = "I ran out of steps before finishing. Try a narrower question."
    return result
