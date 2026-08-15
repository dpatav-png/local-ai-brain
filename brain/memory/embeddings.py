"""Local, dependency-free embeddings.

A hashed character n-gram bag-of-words projected into a fixed-dimension vector.
It is not as good as a trained embedding model, but it:

* runs anywhere, instantly, with zero downloads,
* never sends text off the device,
* is deterministic, which makes semantic-recall tests reliable.

:class:`EmbeddingModel` is an interface, so a real local embedding model
(nomic-embed-text via Ollama, for example) can be swapped in without touching
the memory store.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

_WORD = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "to", "of", "in", "on", "at", "for", "with", "that", "this",
    "it", "as", "i", "my", "me", "you", "your", "we", "our", "do", "does",
    "did", "have", "has", "had", "what", "which", "who", "how", "am",
}


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1]


class EmbeddingModel(ABC):
    dim: int

    @abstractmethod
    def encode(self, text: str) -> list[float]:
        ...


class HashingEmbedding(EmbeddingModel):
    """Hashed bag of words + character trigrams, L2-normalised."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = tokenize(text)
        for word in words:
            vec[self._bucket(word)] += 1.0
            # Character trigrams give partial credit for morphological variants
            # ("organize" / "organizing") and typos.
            padded = f"^{word}$"
            for i in range(len(padded) - 2):
                vec[self._bucket(padded[i : i + 3])] += 0.35
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))  # inputs are already L2-normalised
