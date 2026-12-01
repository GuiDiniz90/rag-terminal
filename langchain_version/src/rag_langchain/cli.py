"""Terminal interface for the LangChain version."""

import argparse
import sys
from pathlib import Path

from langchain_core.documents import Document

from rag_langchain.generation import (
    PROMPT,
    LLMError,
    build_chain,
    create_llm,
    format_context,
    stream_answer,
)
from rag_langchain.ingestion import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    load_directory,
    split_documents,
)
from rag_langchain.retrieval import (
    DEFAULT_MODEL,
    build_store,
    citation,
    create_embeddings,
    load_store,
    read_model_name,
    save_store,
    search,
)

DEFAULT_INDEX_DIR = Path(".index-lc")


def run_ingest(args: argparse.Namespace) -> None:
    documents = load_directory(args.folder)
    chunks = split_documents(documents, args.chunk_size, args.overlap)
    if not chunks:
        raise ValueError(f"No .md, .txt or .pdf text found in '{args.folder}'")
    sources = {doc.metadata["source"] for doc in documents}
    print(f"Loaded {len(sources)} files, split into {len(chunks)} chunks.")

    store = build_store(chunks, create_embeddings(args.model))
    save_store(store, args.index, args.model)
    print(f"Saved {len(chunks)} vectors to '{args.index}'.")


def retrieve(args: argparse.Namespace) -> list[tuple[Document, float]]:
    embeddings = create_embeddings(read_model_name(args.index))
    store = load_store(args.index, embeddings)
    return search(store, args.question, args.top_k)


def run_search(args: argparse.Namespace) -> None:
    results = retrieve(args)
    for number, (document, score) in enumerate(results, start=1):
        print(f"\n[{number}] score {score:.3f} - {citation(document)}")
        print(document.page_content)


def run_ask(args: argparse.Namespace) -> None:
    # Retrieval stays outside the chain, so the chunks and scores remain visible.
    results = retrieve(args)
    documents = [document for document, _ in results]

    if args.show_prompt:
        messages = PROMPT.format_messages(
            context=format_context(documents), question=args.question
        )
        for message in messages:
            print(f"\n--- {message.type} ---\n{message.content}")
        print("\n--- answer ---")

    chain = build_chain(create_llm())
    for token in stream_answer(chain, args.question, documents):
        print(token, end="", flush=True)

    print("\n\nRetrieved sources:")
    for number, (document, score) in enumerate(results, start=1):
        print(f"  [{number}] {citation(document)} (score {score:.3f})")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-lc", description="RAG with LangChain.")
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
    command.set_defaults(handler=run_ingest)

    command = commands.add_parser(
        "search", parents=[query_options], help="show retrieved chunks (no LLM)"
    )
    command.add_argument("question")
    command.set_defaults(handler=run_search)

    command = commands.add_parser(
        "ask", parents=[query_options], help="answer one question"
    )
    command.add_argument("question")
    command.add_argument("--show-prompt", action="store_true")
    command.set_defaults(handler=run_ask)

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
