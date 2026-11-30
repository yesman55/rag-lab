import hashlib
import itertools
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> Vectors: ...


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class HashingEmbedder:
    """Offline, deterministic bag-of-words embedder.

    Unigram and bigram counts are hashed into a fixed-size vector, so it needs no model download or
    API key. It is lexical, not semantic: swap in a real embedding model behind the same protocol to
    compare retrieval quality with the evals.
    """

    def __init__(self, dim: int = 1024) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        # blake2b rather than hash(): Python's str hash is salted per process.
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        sign = 1.0 if value & 1 else -1.0
        return (value >> 1) % self._dim, sign

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = Counter(tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)])
            for feature, count in features.items():
                index, sign = self._bucket(feature)
                vectors[row, index] += sign * (1.0 + math.log(count))
            norm = math.sqrt(float(vectors[row] @ vectors[row]))
            if norm > 0:
                vectors[row] /= norm
        return vectors
