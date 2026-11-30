from dataclasses import dataclass, field
from typing import Protocol

from anthropic.types.beta import BetaToolParam

from raglab.contract import Citation


@dataclass
class ToolOutput:
    content: str
    citations: list[Citation] = field(default_factory=list[Citation])
    is_error: bool = False


class Tool(Protocol):
    @property
    def name(self) -> str: ...

    def definition(self) -> BetaToolParam: ...

    def run(self, tool_input: object) -> ToolOutput: ...
