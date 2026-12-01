"""Generation tests with a fake LLM. Ollama is not needed."""

import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_langchain.generation import (
    PROMPT,
    LLMError,
    build_chain,
    create_llm,
    format_context,
    stream_answer,
)

DOCUMENTS = [
    Document(page_content="the {text}", metadata={"source": "doc.pdf", "page": 2}),
    Document(page_content="more", metadata={"source": "a.md"}),
]


class PromptTests(unittest.TestCase):
    def test_context_numbers_the_sources(self):
        self.assertEqual(
            format_context(DOCUMENTS),
            "[1] (source: doc.pdf, p. 2)\nthe {text}\n\n[2] (source: a.md)\nmore",
        )

    def test_prompt_has_rules_then_context_and_question(self):
        system, human = PROMPT.format_messages(
            context=format_context(DOCUMENTS), question="What?"
        )

        self.assertIn("using only the context", system.content)
        # Braces inside a document must not be read as template variables.
        self.assertIn("the {text}", human.content)
        self.assertTrue(human.content.endswith("Question: What?"))


class ChainTests(unittest.TestCase):
    def test_chain_streams_plain_text(self):
        chain = build_chain(FakeListChatModel(responses=["Resposta [1]."]))

        pieces = list(stream_answer(chain, "What?", DOCUMENTS))

        self.assertGreater(len(pieces), 1)
        self.assertEqual("".join(pieces), "Resposta [1].")

    def test_unreachable_ollama_raises_a_helpful_error(self):
        # Nothing listens on port 1, so this fails without a real server.
        with patch.dict(os.environ, {"OLLAMA_URL": "http://127.0.0.1:1"}):
            chain = build_chain(create_llm())

        with self.assertRaisesRegex(LLMError, "installed and running"):
            list(stream_answer(chain, "What?", DOCUMENTS))

    def test_llm_settings_match_the_original(self):
        with patch.dict(os.environ, {}, clear=True):
            llm = create_llm()

        self.assertEqual(
            (llm.model, llm.base_url, llm.temperature, llm.num_ctx),
            ("qwen2.5:7b", "http://localhost:11434", 0.1, 8192),
        )


if __name__ == "__main__":
    unittest.main()
