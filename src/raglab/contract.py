from typing import Literal

from pydantic import BaseModel, Field

Route = Literal["retrieve", "direct"]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list[ChatTurn])


class Citation(BaseModel):
    chunk_id: str
    source: str
    score: float


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    answer: str
    route: Route
    citations: list[Citation]
    # None on the direct route, where there is nothing to be grounded in.
    grounded: bool | None
    unknown_citations: list[str] = Field(default_factory=list[str])
    refused: bool = False
    tool_calls: int = 0
    usage: Usage = Field(default_factory=Usage)
