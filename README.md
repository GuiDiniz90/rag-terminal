# rag-terminal

Retrieval-Augmented Generation in the terminal, built twice to compare the two approaches: **from scratch** (pure Python, sentence-transformers and NumPy) and **with LangChain**. Both answer questions about your own PDF, Markdown and text files using a local LLM through [Ollama](https://ollama.com/), so nothing is sent to an outside service and nothing costs money.

The goal is to understand every piece of a RAG pipeline before reaching for tools that hide them, and then to see what a framework does and does not change.

## The two versions

| | [`scratch_version/`](scratch_version/README.md) | [`langchain_version/`](langchain_version/README.md) |
|---|---|---|
| Approach | No framework. Every step is a module you can read | The same pipeline with LangChain |
| Command | `rag` | `rag-lc` |
| Package | `rag_terminal` | `rag_langchain` |
| Index | `.index/` | `.index-lc/` |
| Dependencies | numpy, pypdf, sentence-transformers | the same, plus LangChain and its dependencies |

Both have the same commands (`ingest`, `search`, `ask`, `chat`), the same prompt, the same embedding model and the same LLM (`qwen2.5:7b`). Each has its own `pyproject.toml` and its own virtualenv, so they never share dependencies.

The comparison, with results on the same questions, is in [`langchain_version/COMPARISON.md`](langchain_version/COMPARISON.md). In short: the embedding model changed the answers much more than the framework did.

## Repository layout

```text
.
├── data/
│   ├── sample/              # three fictional documents, used by both versions
│   └── docs/                # your own documents (ignored by git)
├── scratch_version/         # the from-scratch pipeline
│   ├── src/rag_terminal/
│   ├── tests/
│   └── pyproject.toml
└── langchain_version/       # the LangChain pipeline
    ├── src/rag_langchain/
    ├── tests/
    ├── compare.py           # runs both versions on the same questions
    ├── COMPARISON.md
    ├── PLAN.md
    └── pyproject.toml
```

## Getting started

You need Python 3.10+ and, for answers, [Ollama](https://ollama.com/download) with `ollama pull qwen2.5:7b`. Pick a version and follow its README:

```powershell
cd scratch_version              # or: cd langchain_version
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
rag ingest ../data/sample       # rag-lc in the LangChain version
rag search "What time does the sales model refresh?"
```

Run the commands from inside the version's folder: the index is saved there, and `../data` points to the shared documents.

## Roadmap

- [x] **Phase 1: RAG from scratch.** `scratch_version/`, plus a LangChain rebuild and a comparison in `langchain_version/`.
- [ ] **Phase 2: Chat with documents.** pgvector on Neon, Streamlit UI, file upload, conversation history.
- [ ] **Phase 3: Better retrieval.** Hybrid search (`tsvector` + pgvector), cross-encoder reranking, chunking comparison, metadata filters, evaluation with recall@k, faithfulness and relevance (Ragas) on 30–50 questions.
- [ ] **Phase 4: RAG over structured data.** Text-to-SQL combined with RAG over the data dictionary and table documentation.
- [ ] **Phase 5: Production version.** FastAPI and Docker on Render, scheduled ingestion, evaluation in CI, observability with Langfuse, and an `LLM_PROVIDER=ollama|groq|claude` switch.

Later phases may live in separate repositories.
