from pathlib import Path

from raglab.config import Settings
from raglab.index.chunker import Chunk, chunk_markdown
from raglab.index.embedder import Embedder, HashingEmbedder
from raglab.index.store import Hit, VectorStore


def build_store(corpus_dir: Path, embedder: Embedder, size: int, overlap: int) -> VectorStore:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(), size, overlap))
    if not chunks:
        raise ValueError(f"No markdown documents found in {corpus_dir}")
    # Embed the heading with the body so section titles count toward relevance.
    vectors = embedder.embed([f"{c.heading}\n{c.text}" for c in chunks])
    return VectorStore(chunks, vectors)


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        if store.dim != embedder.dim:
            raise ValueError(f"Index dim {store.dim} does not match embedder dim {embedder.dim}")
        self.store = store
        self.embedder = embedder

    def search(self, query: str, k: int) -> list[Hit]:
        return self.store.search(self.embedder.embed([query])[0], k)


def load_or_build(settings: Settings) -> Retriever:
    embedder = HashingEmbedder(settings.embedding_dim)
    if settings.index_path.exists():
        store = VectorStore.load(settings.index_path)
    else:
        store = build_store(
            settings.corpus_dir, embedder, settings.chunk_size, settings.chunk_overlap
        )
        store.save(settings.index_path)
    return Retriever(store, embedder)
