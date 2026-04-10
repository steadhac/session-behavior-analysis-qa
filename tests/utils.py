"""
Test utilities: lightweight embedding function for ChromaDB tests.

Replaces ChromaDB's default ONNX/CoreML-backed all-MiniLM-L6-v2 with a
deterministic hash-based embedding so tests run without model downloads or
hardware-specific inference backends (CoreML, CUDA, etc.).

The hash embedding is NOT semantically meaningful — it is only used in unit
tests where we verify API contracts (count, upsert, delete, metadata) rather
than real similarity quality. Integration tests that validate semantic
neighbor retrieval use a fixture that upserts sessions with known labels and
asserts label-level clustering rather than cosine distance ordering.
"""

import hashlib
import numpy as np
from chromadb import EmbeddingFunction, Embeddings


EMBEDDING_DIM = 384  # match all-MiniLM-L6-v2 dimensionality


class HashEmbeddingFunction(EmbeddingFunction):
    """
    Produces deterministic fixed-dimension embeddings from text using SHA-256.

    Two identical strings produce identical vectors.
    Two different strings almost always produce different vectors.
    Vectors are L2-normalised so cosine distance is meaningful.
    """

    def __call__(self, input: list) -> Embeddings:
        embeddings = []
        for text in input:
            seed = int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32)
            rng = np.random.RandomState(seed)
            vec = rng.randn(EMBEDDING_DIM).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-10
            embeddings.append(vec.tolist())
        return embeddings
