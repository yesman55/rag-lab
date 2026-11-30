from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from raglab.contract import Route

DATA_DIR = Path(__file__).parent / "data"


class RetrievalCase(BaseModel):
    question: str
    relevant_sources: list[str]


class RouterCase(BaseModel):
    message: str
    route: Route


def load_retrieval_cases(path: Path = DATA_DIR / "retrieval_cases.json") -> list[RetrievalCase]:
    return TypeAdapter(list[RetrievalCase]).validate_json(path.read_text())


def load_router_cases(path: Path = DATA_DIR / "router_cases.json") -> list[RouterCase]:
    return TypeAdapter(list[RouterCase]).validate_json(path.read_text())
