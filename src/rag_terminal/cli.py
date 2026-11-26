"""Terminal interface that wires the pipeline steps together."""

import argparse
import sys
from pathlib import Path

from rag_terminal.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_documents
from rag_terminal.embedder import DEFAULT_MODEL, Embedder
from rag_terminal.llm import LLMError, stream_chat
from rag_terminal.loader import load_directory
from rag_terminal.prompt import build_messages
from rag_terminal.store import SearchResult, VectorStore

DEFAULT_INDEX_DIR = Path(".index")


def ingest(args: argparse.Namespace) -> None:
    documents = load_directory(args.folder)
    chunks = chunk_documents(documents, args.chunk_size, args.overlap)
    if not chunks:
        raise ValueError(f"No .md, .txt or .pdf text found in '{args.folder}'")
    sources = {doc.source for doc in documents}
    print(f"Loaded {len(sources)} files, split into {len(chunks)} chunks.")

    embedder = Embedder(args.model)
    texts = [chunk.text for chunk in chunks]
    truncated = embedder.count_truncated(texts)
    if truncated:
        print(
            f"Warning: {truncated} chunks exceed the model's token limit and will be "
            "truncated. Use a smaller --chunk-size."
        )

    store = VectorStore(chunks, embedder.embed_passages(texts), embedder.model_name)
    store.save(args.index)
    rows, dimensions = store.embeddings.shape
    print(f"Saved {rows} vectors of {dimensions} dimensions to '{args.index}'.")


def retrieve(
    store: VectorStore, embedder: Embedder, question: str, top_k: int
) -> list[SearchResult]:
    return store.search(embedder.embed_query(question), top_k)


def print_answer(question: str, results: list[SearchResult], show_prompt: bool) -> None:
    messages = build_messages(question, results)
    if show_prompt:
        for message in messages:
            print(f"\n--- {message['role']} ---\n{message['content']}")
        print("\n--- answer ---")

    for token in stream_chat(messages):
        print(token, end="", flush=True)

    print("\n\nRetrieved sources:")
    for number, result in enumerate(results, start=1):
        print(f"  [{number}] {result.chunk.citation} (score {result.score:.3f})")


def search(args: argparse.Namespace) -> None:
    store = VectorStore.load(args.index)
    results = retrieve(store, Embedder(store.model_name), args.question, args.top_k)
    for number, result in enumerate(results, start=1):
        print(f"\n[{number}] score {result.score:.3f} - {result.chunk.citation}")
        print(result.chunk.text)


def ask(args: argparse.Namespace) -> None:
    store = VectorStore.load(args.index)
    results = retrieve(store, Embedder(store.model_name), args.question, args.top_k)
    print_answer(args.question, results, args.show_prompt)


def chat(args: argparse.Namespace) -> None:
    store = VectorStore.load(args.index)
    embedder = Embedder(store.model_name)  # load the model once for all questions
    print("Ask about your documents. Each question is independent. Type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        try:
            results = retrieve(store, embedder, question, args.top_k)
            print_answer(question, results, args.show_prompt)
        except LLMError as error:
            print(f"\nError: {error}")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG from scratch.")
    commands = parser.add_subparsers(dest="command", required=True)

    index_option = argparse.ArgumentParser(add_help=False)
    index_option.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)

    query_options = argparse.ArgumentParser(add_help=False, parents=[index_option])
    query_options.add_argument("--top-k", type=positive_int, default=4)

    command = commands.add_parser(
        "ingest", parents=[index_option], help="index a folder of documents"
    )
    command.add_argument("folder", type=Path)
    command.add_argument("--chunk-size", type=positive_int, default=DEFAULT_CHUNK_SIZE)
    command.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    command.add_argument("--model", default=DEFAULT_MODEL, help="embedding model")
    command.set_defaults(handler=ingest)

    command = commands.add_parser(
        "search", parents=[query_options], help="show retrieved chunks (no LLM)"
    )
    command.add_argument("question")
    command.set_defaults(handler=search)

    command = commands.add_parser(
        "ask", parents=[query_options], help="answer one question"
    )
    command.add_argument("question")
    command.add_argument("--show-prompt", action="store_true")
    command.set_defaults(handler=ask)

    command = commands.add_parser(
        "chat", parents=[query_options], help="ask several questions"
    )
    command.add_argument("--show-prompt", action="store_true")
    command.set_defaults(handler=chat)

    return parser


def main() -> None:
    # Windows consoles and pipes may default to a legacy encoding.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    try:
        args.handler(args)
    except (LLMError, FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
