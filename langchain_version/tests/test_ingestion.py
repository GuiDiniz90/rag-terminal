import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfWriter

from rag_langchain.ingestion import load_directory, split_documents


class LoadTests(unittest.TestCase):
    def test_loads_supported_files_with_source_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "sub").mkdir()
            Path(folder, "sub", "a.md").write_text("alpha", encoding="utf-8-sig")
            Path(folder, "b.csv").write_text("ignored", encoding="utf-8")
            Path(folder, "empty.txt").write_text("  ", encoding="utf-8")

            documents = load_directory(Path(folder))

        self.assertEqual(
            [(doc.page_content, doc.metadata) for doc in documents],
            [("alpha", {"source": "sub/a.md"})],
        )

    def test_pdf_page_without_text_is_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            writer.write(Path(folder, "scan.pdf"))

            self.assertEqual(load_directory(Path(folder)), [])

    def test_missing_directory_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            load_directory(Path("does-not-exist"))


class SplitTests(unittest.TestCase):
    def test_chunks_respect_size_and_keep_metadata(self):
        text = " ".join(f"word{i}" for i in range(200))
        metadata = {"source": "report.pdf", "page": 3}

        chunks = split_documents([Document(page_content=text, metadata=metadata)], 100, 30)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 100)
            self.assertEqual(chunk.metadata, metadata)

    def test_prefers_to_cut_between_paragraphs(self):
        text = "first paragraph here\n\nsecond paragraph here"

        chunks = split_documents([Document(page_content=text)], 30, 0)

        self.assertEqual(
            [chunk.page_content for chunk in chunks],
            ["first paragraph here", "second paragraph here"],
        )


if __name__ == "__main__":
    unittest.main()
