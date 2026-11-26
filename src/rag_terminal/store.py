"""Step 4 - Retrieve: a tiny vector store made of a NumPy matrix and a JSON file."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rag_terminal.chunker import Chunk

EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "chunks.json"


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, model_name: str):
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk needs exactly one embedding")
        self.chunks = chunks
        self.embeddings = normalize(embeddings)
        # Vectors from different models are not comparable, so the index
        # records which model built it.
        self.model_name = model_name

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        """Brute-force cosine similarity against every chunk.

        cos(a, b) = a.b / (|a| |b|). All vectors have length 1 here, so a single
        matrix-vector product gives every similarity at once.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self.embeddings @ normalize(query_embedding)
        best = np.argsort(scores)[::-1][:top_k]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / EMBEDDINGS_FILE, self.embeddings)
        metadata = {
            "model_name": self.model_name,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        (directory / METADATA_FILE).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        if not (directory / METADATA_FILE).exists():
            raise FileNotFoundError(
                f"No index found in '{directory}'. Run `rag ingest <folder>` first."
            )
        metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
        return cls(
            [Chunk(**chunk) for chunk in metadata["chunks"]],
            np.load(directory / EMBEDDINGS_FILE),
            metadata["model_name"],
        )
