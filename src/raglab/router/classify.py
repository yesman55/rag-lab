import re
from dataclasses import dataclass

from raglab.contract import Route

_SMALL_TALK = re.compile(
    r"^(hi|hello|hey|yo|thanks|thank you|thx|good (morning|afternoon|evening)|bye|goodbye|"
    r"how are you|what'?s up|who are you|what can you do)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reason: str


def classify(message: str) -> RouteDecision:
    """Cheap, deterministic routing: skip retrieval for small talk, retrieve for everything else.

    Kept rule-based on purpose so routing is free, instant and unit-testable; the router eval
    measures where it gets things wrong before reaching for an LLM classifier.
    """
    text = message.strip()
    if _SMALL_TALK.match(text) and len(text.split()) <= 6:
        return RouteDecision("direct", "small talk")
    return RouteDecision("retrieve", "default: questions go to the knowledge base")
