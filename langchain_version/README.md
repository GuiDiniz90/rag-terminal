# rag-terminal, LangChain version

The same RAG pipeline as the [main project](../README.md), rebuilt with LangChain. It exists to answer three questions: what does the framework do for me, what does it hide, and when is it worth using?

Everything else is held constant: same documents, same chunk size and overlap, same embedding model, same prompt, same LLM (`qwen2.5:7b` on Ollama, temperature 0.1). The commands are the same too: `ingest`, `search`, `ask` and `chat`.

The main README says "no framework". That applies to the from-scratch version only.

## Getting started

You need Python 3.10+ and [Ollama](https://ollama.com/) running with the model pulled (`ollama pull qwen2.5:7b`). This folder has its own `pyproject.toml` and its own virtualenv, so the two versions never share dependencies.

```powershell
# from the repository root
cd langchain_version
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

The first `ingest` downloads the embedding model (about 470 MB).

```powershell
rag-lc ingest ..\data\sample
rag-lc search "How many vacation days can I carry over?"
rag-lc ask "How many vacation days can I carry over?" --show-prompt
rag-lc chat
```

| Command | What it does |
|---|---|
| `ingest <folder>` | loads `.md`, `.txt` and `.pdf`, splits, embeds and saves the index to `.index-lc/` |
| `search <question>` | shows the retrieved chunks and scores, without the LLM |
| `ask <question>` | retrieves, then answers with citations. `--show-prompt` prints the final prompt |
| `chat` | several questions in a row. Each one is independent, with no memory |

Options: `--index`, `--top-k` (default 4), and for `ingest` `--chunk-size` (1000), `--overlap` (200) and `--model`. The environment variables `OLLAMA_MODEL` and `OLLAMA_URL` work as in the original.

Tests, with the virtualenv active:

```powershell
python -m unittest discover -s tests
```

They use fake embeddings and a fake chat model, so neither a model download nor Ollama is needed.

## What replaced what

| Step | From scratch (`src/rag_terminal/`) | LangChain (`src/rag_langchain/`) |
|---|---|---|
| Load files | `loader.py`, own code | `ingestion.py`, own code, producing `Document` objects |
| Split | `chunker.py`, split at whitespace | `RecursiveCharacterTextSplitter` |
| Embed | `embedder.py`, calls `SentenceTransformer` | `HuggingFaceEmbeddings`, which calls `SentenceTransformer` |
| Store and search | `store.py`, NumPy matrix and `argsort` | `InMemoryVectorStore` |
| Prompt | `prompt.py`, list of dicts | `ChatPromptTemplate` |
| Call the LLM | `llm.py`, `urllib` streaming | `ChatOllama` |
| Glue | function calls | `PROMPT \| llm \| StrOutputParser()` (LCEL) |

Two things are the same in both versions:

- **The loader is still hand-written.** The PDF loaders live in `langchain-community`, which is being sunset, so I read PDFs with `pypdf` and wrapped the result in `Document`.
- **`sentence-transformers` still computes the vectors.** `HuggingFaceEmbeddings` is a wrapper around `SentenceTransformer`. The E5 prefixes (`query: ` and `passage: `) are passed through its `encode_kwargs`.

Retrieval stays outside the chain on purpose, so the chunks and scores remain visible for `search`, `ask` and `chat`.

## Comparison

### Size

| Part | From scratch | LangChain |
|---|---|---|
| Load and split | 124 lines (`loader` + `chunker`) | 63 (`ingestion`) |
| Embed, store and search | 111 (`embedder` + `store`) | 71 (`retrieval`) |
| Prompt and LLM | 74 (`prompt` + `llm`) | 79 (`generation`) |
| CLI | 156 | 177 |
| **Total** | **465** | **390** |

About 16% fewer lines (non-blank, comments and docstrings included; `__init__.py` and `__main__.py` excluded). The savings are in splitting, embedding and storing. The prompt and LLM part is the same size, because the Ollama error handling that the original wrote by hand is still needed: the client raises raw `httpx` errors and `ollama.ResponseError`. The CLI is larger in the LangChain version (177 against 156 lines): the framework does not shorten argument parsing or printing.

### Dependencies

Counted from the two virtualenvs. The LangChain one also has the original package installed (for `compare.py`), which adds no dependencies:

| | From scratch | LangChain |
|---|---|---|
| Packages (without `pip` and the project itself) | 47 | 71 |
| Disk size of `site-packages` | 1141 MB | 1170 MB |

LangChain adds 24 packages (`langchain-core`, `langchain-huggingface`, `langchain-ollama`, `langchain-text-splitters`, `langsmith`, `ollama`, `httpx`, `requests`, `orjson` and others). The size barely changes because `torch` dominates both. Both numbers are from the existing virtualenvs, not from fresh environments.

### Results

Details in [`COMPARISON.md`](COMPARISON.md), on 14 questions of my own over two small corpora:

- With the same chunks, LangChain's embeddings and vector store gave the **same scores** as the from-scratch code (difference of about 2e-7).
- The **splitter** is what changed the results. With `e5-small` it moved the right chunk for the expense deadline question from rank 31 to rank 1, and it also left a heading at the end of a chunk.
- The **embedding model mattered more than the framework**: `bge-m3` ranked every right chunk first in both versions, and answered 6 of 6 questions in both, against 3 and 4 of 6 with `e5-small`.

These are tendencies from small tests, not a verdict on which version is better.

### Debugging

- **From scratch**, every step is a few lines of code I wrote, so a surprising result can be traced by reading. The cost is that I wrote everything, bugs included.
- **With LangChain**, the objects are small and inspectable, but the behavior sits in library code. Two examples from this project: the splitter moved the results and I had to compare chunks to see why, and the embeddings wrapper replaces newlines with spaces (I checked that it has no effect on E5 tokens, but it is invisible unless you read the source).
- In both versions, `search` and `--show-prompt` were what told me whether a wrong answer came from retrieval or generation.

## When to use a framework

- **Use LangChain** when you want to swap parts (another embedding provider, vector store or LLM), when you need what comes later (agents, memory, tracing, many integrations), or when the team already knows it.
- **Skip it** when the pipeline is this small and you want to understand or control each step. Here it saved about 75 lines and added 24 packages.
- Either way, **the part that decides quality is not in the framework**: the embedding model, the chunking and the prompt. Build an evaluation before choosing tools.
