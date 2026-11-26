"""Step 3 - Embed: map text to vectors, so that similar meanings end up close together."""

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        # Imported here because it pulls in PyTorch, which takes a few seconds.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # E5 models were trained with these prefixes and retrieve worse without them.
        is_e5 = "e5" in model_name.lower()
        self.query_prefix = "query: " if is_e5 else ""
        self.passage_prefix = "passage: " if is_e5 else ""

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Return one row per text: shape (len(texts), dimensions)."""
        return self.model.encode(
            [self.passage_prefix + text for text in texts], convert_to_numpy=True
        )

    def embed_query(self, question: str) -> np.ndarray:
        """Return a single vector: shape (dimensions,)."""
        return self.model.encode(self.query_prefix + question, convert_to_numpy=True)

    def count_truncated(self, texts: list[str]) -> int:
        """Count the passages longer than the model's input limit.

        The model silently ignores everything past that limit, so the end of
        such a chunk is never searchable.
        """
        limit = self.model.max_seq_length
        return sum(
            len(self.model.tokenizer(self.passage_prefix + text)["input_ids"]) > limit
            for text in texts
        )
