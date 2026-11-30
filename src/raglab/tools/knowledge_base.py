from typing import cast

from anthropic.types.beta import BetaToolParam

from raglab.contract import Citation
from raglab.index.ingest import Retriever
from raglab.prompts.blocks import format_hits
from raglab.tools.base import ToolOutput


class SearchKnowledgeBase:
    def __init__(self, retriever: Retriever, top_k: int) -> None:
        self._retriever = retriever
        self._top_k = top_k

    @property
    def name(self) -> str:
        return "search_knowledge_base"

    def definition(self) -> BetaToolParam:
        return {
            "name": self.name,
            "description": (
                "Search the RAG Lab knowledge base, a small corpus of notes on retrieval-augmented "
                "generation and LLM application patterns. Returns the most relevant passages, each "
                "with an id to cite. Call it again with a rephrased query if the first results "
                "don't cover the question."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A focused search query in plain language.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        }

    def run(self, tool_input: object) -> ToolOutput:
        query = (
            cast(dict[str, object], tool_input).get("query")
            if isinstance(tool_input, dict)
            else None
        )
        if not isinstance(query, str) or not query.strip():
            return ToolOutput("Error: `query` must be a non-empty string.", is_error=True)
        hits = self._retriever.search(query, self._top_k)
        citations = [
            Citation(chunk_id=h.chunk.id, source=h.chunk.source, score=h.score) for h in hits
        ]
        return ToolOutput(format_hits(hits), citations)
