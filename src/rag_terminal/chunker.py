"""Step 2 - Chunk: split documents into pieces small enough to embed and retrieve.

Strategy: fixed size in characters, with overlap. It is the simplest baseline,
which makes it the one to measure other strategies against.
"""

from dataclasses import dataclass

from rag_terminal.loader import Document

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None

    @property
    def citation(self) -> str:
        return self.source if self.page is None else f"{self.source}, p. {self.page}"


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Consecutive chunks share up to `overlap` characters, so that a sentence cut
    at a boundary still shows up with some context in one of them. Cuts move
    back to whitespace to avoid splitting words.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Only accept a cut past the overlap, so that `start` always advances.
            cut = _last_whitespace(text, start + overlap + 1, end + 1)
            if cut != -1:
                end = cut

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break

        start = end - overlap
        # The overlap may begin mid-word: skip ahead to the next word.
        if overlap and not text[start - 1].isspace():
            while start < end and not text[start].isspace():
                start += 1
    return chunks


def _last_whitespace(text: str, low: int, high: int) -> int:
    for index in range(min(high, len(text)) - 1, low - 1, -1):
        if text[index].isspace():
            return index
    return -1


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    # PDFs are chunked page by page, so every chunk has exactly one page to cite.
    return [
        Chunk(piece, doc.source, doc.page)
        for doc in documents
        for piece in split_text(doc.text, chunk_size, overlap)
    ]
