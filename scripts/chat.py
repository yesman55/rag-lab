"""Interactive chat in the terminal, showing the route, citations and grounding for each answer.

uv run python scripts/chat.py
"""

import anthropic

from raglab.clients.claude import ClaudeClient
from raglab.config import Settings
from raglab.contract import ChatRequest, ChatTurn
from raglab.index.ingest import load_or_build
from raglab.pipeline import Pipeline


def main() -> None:
    settings = Settings.from_env()
    pipeline = Pipeline(settings, ClaudeClient(settings), load_or_build(settings))
    history: list[ChatTurn] = []
    print(f"RAG Lab · {settings.model} · effort {settings.effort}. Ctrl-D to quit.\n")

    while True:
        try:
            message = input("you > ").strip()
        except EOFError:
            print()
            return
        if not message:
            continue
        try:
            response = pipeline.run(ChatRequest(message=message, history=history))
        except anthropic.APIStatusError as e:
            print(f"  API error {e.status_code}: {e.message}\n")
            continue
        except anthropic.APIConnectionError:
            print("  Network error: could not reach the API.\n")
            continue

        print(f"bot > {response.answer}")
        grounded = {True: "grounded", False: "UNGROUNDED", None: "n/a"}[response.grounded]
        print(
            f"  [{response.route} · {response.tool_calls} tool calls · {grounded} · "
            f"{response.usage.input_tokens} in / {response.usage.output_tokens} out]"
        )
        for c in response.citations:
            print(f"    {c.chunk_id}  ({c.score:.2f})")
        if response.unknown_citations:
            print(f"    unknown citations: {', '.join(response.unknown_citations)}")
        print()
        history += [
            ChatTurn(role="user", content=message),
            ChatTurn(role="assistant", content=response.answer),
        ]


if __name__ == "__main__":
    main()
