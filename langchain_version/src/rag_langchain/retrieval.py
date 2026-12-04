"""Embed chunks and search them.

Replaces `embedder.py` and `store.py` from the from-scratch version.
"""

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
STORE_FILE = "store.json"
METADATA_FILE = "meta.json"


def create_embeddings(model_name: str = DEFAULT_MODEL) -> HuggingFaceEmbeddings:
    if "e5" not in model_name.lower():
        return HuggingFaceEmbeddings(model_name=model_name)

    # E5 models need a different prefix for documents and for questions.
    # Both must be set: with empty `query_encode_kwargs`, questions would be
    # encoded with `encode_kwargs` and silently get the document prefix.
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"prompt": "passage: "},
        query_encode_kwargs={"prompt": "query: "},
    )


def build_store(chunks: list[Document], embeddings: Embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)  # embeds the chunks here
    return store


def save_store(store: InMemoryVectorStore, directory: Path, model_name: str) -> None:
    store.dump(str(directory / STORE_FILE))  # also creates the directory
    # The store doesn't record which model produced its vectors, and vectors
    # from different models are not comparable, so we save that ourselves.
    (directory / METADATA_FILE).write_text(
        json.dumps({"model_name": model_name}), encoding="utf-8"
    )


def read_model_name(directory: Path) -> str:
    path = directory / METADATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No index found in '{directory}'. Run `rag-lc ingest <folder>` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))["model_name"]


def load_store(directory: Path, embeddings: Embeddings) -> InMemoryVectorStore:
    return InMemoryVectorStore.load(str(directory / STORE_FILE), embeddings)


def search(
    store: InMemoryVectorStore, question: str, top_k: int = 4
) -> list[tuple[Document, float]]:
    """Return (chunk, cosine similarity) pairs, best first."""
    return store.similarity_search_with_score(question, k=top_k)


def citation(document: Document) -> str:
    source = document.metadata["source"]
    page = document.metadata.get("page")
    return source if page is None else f"{source}, p. {page}"
