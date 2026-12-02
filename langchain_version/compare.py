"""Compare the from-scratch pipeline with the LangChain one, changing one thing at a time.

    Round  Chunks       Embeddings and search
    A      original     original      (reference)
    B      original     LangChain     (effect of the embeddings wrapper and the store)
    C      LangChain    LangChain     (additional effect of the splitter)

Run from the repository root, with the LangChain virtualenv active:

    python langchain_version/compare.py --folder data/sample
    python langchain_version/compare.py --folder data --models BAAI/bge-m3

For each question, the right answer is a short text that must appear in the right
chunk. It was chosen from the documents before running anything. The score is the
rank of the first chunk that contains it ("cut" if no chunk contains all of it).
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document

from rag_langchain.ingestion import load_directory, split_documents
from rag_langchain.retrieval import build_store, create_embeddings, search
from rag_terminal.chunker import chunk_documents
from rag_terminal.embedder import Embedder
from rag_terminal.loader import load_directory as load_directory_original
from rag_terminal.store import VectorStore

# (answer text, Portuguese question, English question)
FACTS = [
    ("Up to 7 unused vacation days", "Quantos dias de férias posso levar para o próximo ano?",
     "How many vacation days can I carry over to next year?"),
    ("refreshes every day at 05:30 UTC", "A que horas o modelo semântico de vendas é atualizado?",
     "What time does the sales semantic model refresh?"),
    ("reimbursed up to 62 US dollars", "Qual o limite de reembolso de refeição em viagem?",
     "What is the meal reimbursement limit on business trips?"),
    ("within 30 days of the purchase", "Qual o prazo para enviar um relatório de despesas?",
     "How long do I have to submit an expense report?"),
    ("up to 450 US dollars", "Quanto posso pedir de reembolso para equipamentos de home office?",
     "How much can I claim for home office equipment?"),
    ("finance director", "Quem precisa aprovar o acesso a dashboards com salários?",
     "Who must approve access to dashboards with salary information?"),
    ("called Lantern Day", "O que é o Lantern Day?", "What is Lantern Day?"),
]
# Not in any document: only the best score is recorded.
NO_ANSWER = [
    ("Qual é a política de licença parental?", "What is the parental leave policy?"),
]

# A ranker returns every chunk as (text, score), best first.
Ranker = Callable[[str], list[tuple[str, float]]]


def original_ranker(chunks, model: str) -> Ranker:
    embedder = Embedder(model)
    store = VectorStore(chunks, embedder.embed_passages([c.text for c in chunks]), model)

    def rank(question: str) -> list[tuple[str, float]]:
        results = store.search(embedder.embed_query(question), len(chunks))
        return [(result.chunk.text, result.score) for result in results]

    return rank


def langchain_ranker(documents: list[Document], model: str) -> Ranker:
    store = build_store(documents, create_embeddings(model))

    def rank(question: str) -> list[tuple[str, float]]:
        return [(doc.page_content, score) for doc, score in search(store, question, len(documents))]

    return rank


def to_documents(chunks) -> list[Document]:
    return [
        Document(
            page_content=chunk.text,
            metadata={"source": chunk.source} | ({"page": chunk.page} if chunk.page else {}),
        )
        for chunk in chunks
    ]


def position(results: list[tuple[str, float]], answer: str) -> int | None:
    for index, (text, _) in enumerate(results, start=1):
        if answer in text:
            return index
    return None


def show(rank: int | None) -> str:
    return "cut" if rank is None else str(rank)


def compare(folder: Path, model: str, size: int, overlap: int, top_k: int) -> None:
    own_chunks = chunk_documents(load_directory_original(folder), size, overlap)
    lc_chunks = split_documents(load_directory(folder), size, overlap)
    rankers = {
        "A": original_ranker(own_chunks, model),
        "B": langchain_ranker(to_documents(own_chunks), model),
        "C": langchain_ranker(lc_chunks, model),
    }
    print(f"\n## {model} on `{folder}`: {len(own_chunks)} chunks (A, B) vs {len(lc_chunks)} chunks (C)\n")

    print("| Language | Question | A | B | C |")
    print("|---|---|---|---|---|")
    ranks = {round_: {"pt": [], "en": []} for round_ in rankers}
    biggest_a_b_gap = 0.0
    for answer, pt, en in FACTS:
        for language, question in (("pt", pt), ("en", en)):
            results = {name: rank(question) for name, rank in rankers.items()}
            positions = {name: position(found, answer) for name, found in results.items()}
            for name in rankers:
                ranks[name][language].append(positions[name])
            # A and B hold the same chunks, so their score lists should match.
            gap = max(abs(a[1] - b[1]) for a, b in zip(results["A"], results["B"]))
            biggest_a_b_gap = max(biggest_a_b_gap, gap)
            print(f"| {language} | {question} | " + " | ".join(show(positions[n]) for n in "ABC") + " |")

    print("\n| Round | PT: right chunk 1st | PT: in top " + str(top_k) + " | EN: right chunk 1st | EN: in top " + str(top_k) + " |")
    print("|---|---|---|---|---|")
    for name, by_language in ranks.items():
        cells = []
        for language in ("pt", "en"):
            values = by_language[language]
            cells.append(f"{sum(v == 1 for v in values)} / {len(values)}")
            cells.append(f"{sum(v is not None and v <= top_k for v in values)} / {len(values)}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\nLargest score difference between A and B on the same chunks: {biggest_a_b_gap:.2e}")

    print("\nQuestions with no answer in the documents, best score in each round:")
    for pt, en in NO_ANSWER:
        for question in (pt, en):
            tops = {name: rank(question)[0] for name, rank in rankers.items()}
            print(f"- {question} -> " + ", ".join(f"{n}: {tops[n][1]:.3f}" for n in "ABC"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("data/sample"))
    parser.add_argument("--models", nargs="+", default=["intfloat/multilingual-e5-small"])
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    for model in args.models:
        compare(args.folder, model, args.chunk_size, args.overlap, args.top_k)


if __name__ == "__main__":
    main()
