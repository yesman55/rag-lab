import re
from dataclasses import dataclass

_CITATION = re.compile(r"\[([a-z0-9][a-z0-9_-]*#\d+)\]")


@dataclass(frozen=True)
class GroundingReport:
    cited: list[str]
    unknown: list[str]

    @property
    def grounded(self) -> bool:
        return bool(self.cited) and not self.unknown


def check_citations(answer: str, retrieved_ids: set[str]) -> GroundingReport:
    """Check that every [chunk-id] citation in the answer points at a retrieved passage.

    An answer with no citations, or one citing ids the model never saw, is reported ungrounded.
    """
    cited = list(dict.fromkeys(_CITATION.findall(answer)))
    return GroundingReport(cited=cited, unknown=[c for c in cited if c not in retrieved_ids])
