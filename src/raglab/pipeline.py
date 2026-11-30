from dataclasses import dataclass

from anthropic.types.beta import BetaMessageParam

from raglab.agent.runner import run_agent
from raglab.clients.claude import MessagesClient
from raglab.config import Settings
from raglab.contract import ChatRequest, ChatResponse, Citation
from raglab.index.ingest import Retriever
from raglab.prompts.system import build_system_prompt
from raglab.router.classify import classify
from raglab.safety.grounding import check_citations
from raglab.tools.base import Tool
from raglab.tools.knowledge_base import SearchKnowledgeBase


@dataclass
class Pipeline:
    """One chat turn: route -> (retrieve via tools) -> generate -> check grounding."""

    settings: Settings
    client: MessagesClient
    retriever: Retriever

    def run(self, request: ChatRequest) -> ChatResponse:
        decision = classify(request.message)
        tools: list[Tool] = []
        if decision.route == "retrieve":
            tools.append(SearchKnowledgeBase(self.retriever, self.settings.top_k))

        messages: list[BetaMessageParam] = []
        for turn in request.history:
            if turn.role == "user":
                messages.append({"role": "user", "content": turn.content})
            else:
                messages.append({"role": "assistant", "content": turn.content})
        messages.append({"role": "user", "content": request.message})

        result = run_agent(
            self.client,
            build_system_prompt(decision.route),
            messages,
            tools,
            self.settings.max_tool_turns,
        )

        retrieved: dict[str, Citation] = {}
        for citation in result.citations:
            best = retrieved.get(citation.chunk_id)
            if best is None or citation.score > best.score:
                retrieved[citation.chunk_id] = citation

        report = check_citations(result.text, set(retrieved))
        return ChatResponse(
            answer=result.text,
            route=decision.route,
            citations=[retrieved[c] for c in report.cited if c in retrieved],
            grounded=None if decision.route == "direct" or result.refused else report.grounded,
            unknown_citations=report.unknown,
            refused=result.refused,
            tool_calls=result.tool_calls,
            usage=result.usage,
        )
