"""Tests for the deterministic parts of the pipeline. No model download needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rag_terminal.chunker import Chunk, chunk_documents, split_text
from rag_terminal.loader import Document, load_directory
from rag_terminal.prompt import build_messages
from rag_terminal.store import SearchResult, VectorStore


class ChunkerTests(unittest.TestCase):
    def test_short_text_is_a_single_chunk(self):
        self.assertEqual(split_text("hello world", 100, 20), ["hello world"])

    def test_chunks_respect_size_and_keep_whole_words(self):
        words = [f"word{i}" for i in range(200)]
        chunks = split_text(" ".join(words), 100, 30)

        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        seen = [word for chunk in chunks for word in chunk.split()]
        self.assertEqual(set(seen), set(words))

    def test_consecutive_chunks_overlap(self):
        chunks = split_text(" ".join(f"word{i}" for i in range(50)), 100, 30)

        for previous, current in zip(chunks, chunks[1:]):
            self.assertIn(current.split()[0], previous.split())

    def test_text_without_whitespace_is_not_lost(self):
        chunks = split_text("a" * 250, 100, 0)

        self.assertEqual("".join(chunks), "a" * 250)

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            split_text("text", 100, 100)

    def test_page_is_kept_for_citation(self):
        chunks = chunk_documents([Document("some text", "report.pdf", 3)])

        self.assertEqual(chunks[0].citation, "report.pdf, p. 3")


class LoaderTests(unittest.TestCase):
    def test_loads_supported_files_only(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "a.md").write_text("alpha", encoding="utf-8-sig")
            Path(folder, "b.csv").write_text("ignored", encoding="utf-8")
            Path(folder, "empty.txt").write_text("  ", encoding="utf-8")

            documents = load_directory(Path(folder))

        self.assertEqual(documents, [Document("alpha", "a.md")])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk("x", "x.md"), Chunk("y", "y.md"), Chunk("xy", "xy.md")]
        # Different lengths on purpose: cosine similarity must ignore magnitude.
        embeddings = np.array([[10.0, 0.0], [0.0, 1.0], [3.0, 3.0]])
        self.store = VectorStore(self.chunks, embeddings, "test-model")

    def test_ranks_by_cosine_similarity(self):
        results = self.store.search(np.array([2.0, 0.0]), top_k=3)

        self.assertEqual([r.chunk.text for r in results], ["x", "xy", "y"])
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[1].score, 2**-0.5)

    def test_top_k_larger_than_index(self):
        self.assertEqual(len(self.store.search(np.array([1.0, 0.0]), top_k=10)), 3)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            self.store.save(Path(folder))
            loaded = VectorStore.load(Path(folder))

        self.assertEqual(loaded.chunks, self.chunks)
        self.assertEqual(loaded.model_name, "test-model")
        np.testing.assert_allclose(loaded.embeddings, self.store.embeddings)


class PromptTests(unittest.TestCase):
    def test_prompt_numbers_sources_and_includes_question(self):
        results = [SearchResult(Chunk("the text", "doc.pdf", 2), 0.9)]

        user_message = build_messages("What?", results)[-1]["content"]

        self.assertIn("[1] (source: doc.pdf, p. 2)\nthe text", user_message)
        self.assertTrue(user_message.endswith("Question: What?"))


if __name__ == "__main__":
    unittest.main()
