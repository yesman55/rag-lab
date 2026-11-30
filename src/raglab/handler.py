from fastapi import FastAPI

from raglab.clients.claude import ClaudeClient
from raglab.config import Settings
from raglab.contract import ChatRequest, ChatResponse
from raglab.index.ingest import load_or_build
from raglab.pipeline import Pipeline


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    if pipeline is None:
        settings = Settings.from_env()
        pipeline = Pipeline(settings, ClaudeClient(settings), load_or_build(settings))

    app = FastAPI(title="RAG Lab")

    @app.get("/health")
    def health() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    @app.post("/chat")
    def chat(request: ChatRequest) -> ChatResponse:  # pyright: ignore[reportUnusedFunction]
        return pipeline.run(request)

    return app
