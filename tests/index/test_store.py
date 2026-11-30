from pathlib import Path

import numpy as np

from fakes import corpus_retriever
from raglab.index.chunker import Chunk
from raglab.index.embedder import HashingEmbedder
from raglab.index.store import VectorStore


def test_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(256)
    first, second = (
        embedder.embed(["chunk overlap matters"]),
        embedder.embed(["chunk overlap matters"]),
    )
    np.testing.assert_array_equal(first, second)
    assert abs(float(first[0] @ first[0]) - 1.0) < 1e-5


def test_search_ranks_relevant_chunk_first() -> None:
    embedder = HashingEmbedder(256)
    chunks = [
        Chunk(id="a#0", source="a", heading="Cats", text="Cats purr and chase mice."),
        Chunk(id="b#0", source="b", heading="Rockets", text="Rockets burn fuel to reach orbit."),
    ]
    store = VectorStore(chunks, embedder.embed([c.text for c in chunks]))
    hits = store.search(embedder.embed(["how do rockets reach orbit"])[0], k=2)
    assert hits[0].chunk.id == "b#0"


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    store = corpus_retriever().store
    path = tmp_path / "index.json"
    store.save(path)
    loaded = VectorStore.load(path)
    assert [c.id for c in loaded.chunks] == [c.id for c in store.chunks]
    np.testing.assert_allclose(loaded.vectors, store.vectors, rtol=1e-6)


def test_corpus_question_finds_its_document() -> None:
    hits = corpus_retriever().search("why do consecutive chunks overlap", k=4)
    assert hits[0].chunk.source == "chunking"
