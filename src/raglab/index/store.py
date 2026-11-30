from pathlib import Path

import numpy as np
from pydantic import BaseModel

from raglab.index.chunker import Chunk
from raglab.index.embedder import Vectors


class Hit(BaseModel):
    chunk: Chunk
    score: float


class _IndexFile(BaseModel):
    dim: int
    chunks: list[Chunk]
    vectors: list[list[float]]


class VectorStore:
    """In-memory cosine-similarity store. Vectors are expected to be L2-normalized."""

    def __init__(self, chunks: list[Chunk], vectors: Vectors) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def search(self, query: Vectors, k: int) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ query.reshape(-1)
        top: list[int] = np.argsort(-scores)[:k].tolist()
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in top if scores[i] > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _IndexFile(dim=self.dim, chunks=self.chunks, vectors=self.vectors.tolist())
        path.write_text(data.model_dump_json())

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        data = _IndexFile.model_validate_json(path.read_text())
        vectors = np.array(data.vectors, dtype=np.float32).reshape(len(data.chunks), data.dim)
        return cls(data.chunks, vectors)
