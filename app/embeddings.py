"""Embedding backends.

- "default": Chroma's bundled ONNX MiniLM model (local, no API key; downloads ~80MB on first use).
- "hash":    deterministic bag-of-words hashing. Offline and instant; for tests/demos only.
"""
import hashlib
import math
import re


class HashEmbedder:
    dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in re.findall(r"\w+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            v = [math.sqrt(x) for x in v]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


class DefaultEmbedder:
    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._ef = DefaultEmbeddingFunction()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in e] for e in self._ef(texts)]


def get_embedder(backend: str):
    if backend == "hash":
        return HashEmbedder()
    if backend == "default":
        return DefaultEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}' (use 'default' or 'hash')")
