"""Run the CLI commands end to end, with fake models."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_langchain import cli


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            parsed = cli.build_parser().parse_args(args)
            parsed.handler(parsed)
        return output.getvalue()

    @patch.object(cli, "create_llm", lambda: FakeListChatModel(responses=["Fake [1]."]))
    @patch.object(cli, "create_embeddings", lambda _: DeterministicFakeEmbedding(size=16))
    def test_ingest_search_and_ask(self):
        with tempfile.TemporaryDirectory() as folder:
            docs, index = Path(folder, "docs"), str(Path(folder, "index"))
            docs.mkdir()
            Path(docs, "a.md").write_text("some content", encoding="utf-8")

            ingested = self.run_cli("ingest", str(docs), "--index", index)
            searched = self.run_cli("search", "question?", "--index", index)
            asked = self.run_cli("ask", "question?", "--index", index, "--show-prompt")

        self.assertIn("split into 1 chunks", ingested)
        self.assertIn("a.md\nsome content", searched)
        self.assertIn("--- system ---", asked)
        self.assertIn("Question: question?\n\n--- answer ---\nFake [1].", asked)
        self.assertIn("Retrieved sources:\n  [1] a.md (score", asked)

    @patch.object(cli, "create_llm", lambda: FakeListChatModel(responses=["Fake [1]."]))
    @patch.object(cli, "create_embeddings", lambda _: DeterministicFakeEmbedding(size=16))
    def test_chat_answers_each_question_then_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            docs, index = Path(folder, "docs"), str(Path(folder, "index"))
            docs.mkdir()
            Path(docs, "a.md").write_text("some content", encoding="utf-8")
            self.run_cli("ingest", str(docs), "--index", index)

            with patch("builtins.input", side_effect=["first?", "", "second?", "exit"]):
                chatted = self.run_cli("chat", "--index", index)

        self.assertEqual(chatted.count("Retrieved sources:"), 2)
        self.assertIn("Fake [1].", chatted)


if __name__ == "__main__":
    unittest.main()
