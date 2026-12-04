"""Load and chunk documents.

Replaces `loader.py` and `chunker.py` from the from-scratch version.
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200


def load_file(path: Path, source: str) -> list[Document]:
    # Written by hand: LangChain's file loaders live in `langchain-community`,
    # which is being sunset.
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        documents = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": source, "page": number},
            )
            for number, page in enumerate(PdfReader(path).pages, start=1)
        ]
    else:
        text = path.read_text(encoding="utf-8-sig")
        documents = [Document(page_content=text, metadata={"source": source})]

    return [doc for doc in documents if doc.page_content.strip()]


def load_directory(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            loaded = load_file(path, path.relative_to(directory).as_posix())
            if not loaded:
                print(f"Warning: no text extracted from {path.name}")
            documents.extend(loaded)
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Document]:
    """Split documents into chunks. Each chunk keeps its document's metadata.

    The splitter tries to cut between paragraphs ("\\n\\n") first, then between
    lines, then between words, and only then inside a word.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    return splitter.split_documents(documents)
