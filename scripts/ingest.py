"""Rebuild the vector index from content/corpus.

uv run python scripts/ingest.py
"""

from raglab.config import Settings
from raglab.index.embedder import HashingEmbedder
from raglab.index.ingest import build_store


def main() -> None:
    settings = Settings.from_env()
    store = build_store(
        settings.corpus_dir,
        HashingEmbedder(settings.embedding_dim),
        settings.chunk_size,
        settings.chunk_overlap,
    )
    store.save(settings.index_path)
    sources = len({c.source for c in store.chunks})
    print(f"Indexed {len(store.chunks)} chunks from {sources} documents -> {settings.index_path}")


if __name__ == "__main__":
    main()
