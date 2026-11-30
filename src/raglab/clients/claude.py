import os
from typing import Protocol

import anthropic
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaToolParam

from raglab.config import Settings

# Re-runs a request declined by a safety classifier on Anthropic's recommended fallback model,
# server-side, instead of returning the refusal. "default" routes by refusal category.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class MessagesClient(Protocol):
    def create(
        self, *, system: str, messages: list[BetaMessageParam], tools: list[BetaToolParam]
    ) -> BetaMessage: ...


class ClaudeClient:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self._settings = settings
        # RAGLAB_API_KEY if set; otherwise the SDK resolves its own default credentials.
        self._client = client or anthropic.Anthropic(api_key=os.environ.get("RAGLAB_API_KEY"))

    def create(
        self, *, system: str, messages: list[BetaMessageParam], tools: list[BetaToolParam]
    ) -> BetaMessage:
        return self._client.beta.messages.create(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            output_config={"effort": self._settings.effort},
            # Caches the stable prefix (tools + system + earlier turns) across the tool loop.
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
