"""Step 1 - Load: turn files on disk into plain text, remembering where it came from."""

from dataclasses import dataclass
from pathlib import Path

TEXT_SUFFIXES = {".md", ".txt"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


@dataclass
class Document:
    text: str
    source: str
    page: int | None = None  # only PDFs have pages


def load_file(path: Path, source: str) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = [
            Document(page.extract_text() or "", source, number)
            for number, page in enumerate(PdfReader(path).pages, start=1)
        ]
    else:
        # utf-8-sig drops the BOM that some Windows editors add.
        pages = [Document(path.read_text(encoding="utf-8-sig"), source)]

    return [doc for doc in pages if doc.text.strip()]


def load_directory(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            loaded = load_file(path, path.relative_to(directory).as_posix())
            if not loaded:
                # Typical for scanned PDFs: they are images and would need OCR.
                print(f"Warning: no text extracted from {path.name}")
            documents.extend(loaded)
    return documents
