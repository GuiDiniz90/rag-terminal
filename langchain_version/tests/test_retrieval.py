"""Retrieval tests with fake models. No download needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_langchain.retrieval import (
    build_store,
    citation,
    create_embeddings,
    load_store,
    read_model_name,
    save_store,
    search,
)

CHUNKS = [
    Document(page_content="férias", metadata={"source": "a.md"}),
    Document(page_content="expenses", metadata={"source": "b.pdf", "page": 2}),
    Document(page_content="dashboards", metadata={"source": "c.md"}),
]


class StoreTests(unittest.TestCase):
    def setUp(self):
        # Same text, same vector. The vectors carry no meaning.
        self.embeddings = DeterministicFakeEmbedding(size=32)
        self.store = build_store(CHUNKS, self.embeddings)

    def test_identical_text_ranks_first_with_score_one(self):
        results = search(self.store, "expenses", top_k=3)

        self.assertEqual(results[0][0].page_content, "expenses")
        self.assertAlmostEqual(results[0][1], 1.0)
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_top_k_limits_and_tolerates_large_values(self):
        self.assertEqual(len(search(self.store, "x", top_k=2)), 2)
        self.assertEqual(len(search(self.store, "x", top_k=10)), 3)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder, "index")
            save_store(self.store, index, "test-model")
            model_name = read_model_name(index)
            loaded = load_store(index, self.embeddings)

        self.assertEqual(model_name, "test-model")
        before = search(self.store, "férias", top_k=3)
        after = search(loaded, "férias", top_k=3)
        self.assertEqual(
            [(d.page_content, d.metadata) for d, _ in after],
            [(d.page_content, d.metadata) for d, _ in before],
        )

    def test_missing_index_has_a_helpful_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "rag-lc ingest"):
            read_model_name(Path("does-not-exist"))

    def test_citation_includes_page_only_for_pdfs(self):
        self.assertEqual(citation(CHUNKS[0]), "a.md")
        self.assertEqual(citation(CHUNKS[1]), "b.pdf, p. 2")


class PrefixTests(unittest.TestCase):
    """Check what LangChain passes to sentence-transformers."""

    def prompts_used(self, model_name: str) -> list[str | None]:
        with patch("sentence_transformers.SentenceTransformer") as model_class:
            model = model_class.return_value
            model.encode.return_value = np.zeros((1, 4))
            embeddings = create_embeddings(model_name)
            embeddings.embed_documents(["a document"])
            embeddings.embed_query("a question")
        return [call.kwargs.get("prompt") for call in model.encode.call_args_list]

    def test_e5_gets_a_different_prefix_for_documents_and_questions(self):
        self.assertEqual(
            self.prompts_used("intfloat/multilingual-e5-small"),
            ["passage: ", "query: "],
        )

    def test_other_models_get_no_prefix(self):
        self.assertEqual(self.prompts_used("some/other-model"), [None, None])


if __name__ == "__main__":
    unittest.main()
