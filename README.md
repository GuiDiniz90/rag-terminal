# rag-terminal

Retrieval-Augmented Generation **from scratch**, in the terminal. No LangChain, no LlamaIndex, no vector database: just Python, [sentence-transformers](https://sbert.net/) and NumPy, plus [pypdf](https://pypdf.readthedocs.io/) to read PDFs and [Ollama](https://ollama.com/) to run the LLM locally. It costs nothing to run.

The goal is to understand every piece of a RAG pipeline before reaching for tools that hide them.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (rag ingest)"]
        A[PDF / MD / TXT] --> B[Load] --> C[Chunk] --> D[Embed] --> E[(".index/<br>embeddings.npy<br>chunks.json")]
    end
    subgraph Query["Query (rag ask / rag chat)"]
        Q[Question] --> QE[Embed] --> S[Cosine similarity<br>top-k] --> P[Build prompt] --> L[LLM via Ollama] --> R[Answer + sources]
    end
    E --> S
```

Each step lives in its own module, meant to be read in this order:

| Step | Module | What it does |
|---|---|---|
| 1. Load | [`loader.py`](src/rag_terminal/loader.py) | Reads files into text, keeping the file name and PDF page number |
| 2. Chunk | [`chunker.py`](src/rag_terminal/chunker.py) | Fixed-size chunks with overlap, cut at whitespace |
| 3. Embed | [`embedder.py`](src/rag_terminal/embedder.py) | Turns text into 384-dimension vectors |
| 4. Retrieve | [`store.py`](src/rag_terminal/store.py) | Brute-force cosine similarity in NumPy |
| 5. Augment | [`prompt.py`](src/rag_terminal/prompt.py) | Numbers the retrieved chunks and adds grounding rules |
| 6. Generate | [`llm.py`](src/rag_terminal/llm.py) | Streams the answer from Ollama's HTTP API (standard library only) |

[`cli.py`](src/rag_terminal/cli.py) wires them together.

## Getting started

Requires Python 3.10+ (developed on 3.14). The commands below use PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -e .
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` first.

### 1. Index and search (no LLM needed)

```powershell
rag ingest data/sample
rag search "What time does the sales model refresh?"
```

The first run downloads the embedding model from Hugging Face (a few hundred MB). The warnings about `HF_TOKEN` and symlinks are harmless.

`data/sample/` holds three short documents about a **fictional** company. Since the LLM cannot know these facts from its training data, a correct answer has to come from retrieval.

### 2. Generate answers

Install [Ollama](https://ollama.com/download), then download a model:

```powershell
ollama pull qwen2.5:7b
rag ask "How many vacation days can I carry over?" --show-prompt
rag chat
```

`--show-prompt` prints exactly what is sent to the LLM, which is the quickest way to tell a retrieval problem from a generation problem.

### Using your own documents

Put `.pdf`, `.md` or `.txt` files in `data/docs/` (ignored by git) and run `rag ingest data/docs`. Subfolders are included. Each `ingest` replaces the previous index.

## Commands

| Command | Description |
|---|---|
| `rag ingest <folder>` | Build the index. Options: `--chunk-size` (1000), `--overlap` (200), `--model` |
| `rag search "<question>"` | Show the retrieved chunks and scores, without calling the LLM |
| `rag ask "<question>"` | Answer one question. Option: `--show-prompt` |
| `rag chat` | Ask several questions, loading the embedding model only once |

All commands accept `--index <dir>` (default `.index`), and the query commands accept `--top-k` (default 4). `python -m rag_terminal` works the same as `rag`.

| Environment variable | Default |
|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` |
| `OLLAMA_URL` | `http://localhost:11434` |

## Design decisions and trade-offs

**Embedding model: `intfloat/multilingual-e5-small`.** It is small enough for a CPU and multilingual, so a question in Portuguese can retrieve an English document. An English-only model such as `bge-small-en` would not be a good fit for that. E5 models expect `query:` and `passage:` prefixes, which the embedder adds.

**Chunking: 1000 characters with 200 overlap.** A deliberately simple baseline to compare other strategies against. The size is a starting point, not a tuned value. The model truncates input beyond 512 tokens without raising an error, so `ingest` counts tokens and warns when a chunk is too long. Characters are only a proxy for tokens.

**PDFs are chunked page by page.** Every chunk has exactly one page to cite. The cost is that a passage spanning two pages gets split.

**Vector store: a NumPy matrix.** Vectors are normalized to length 1, so cosine similarity is a single matrix-vector product. Exact brute-force search is enough for a few thousand chunks and keeps the math visible. A vector database comes in the next phase.

**Grounding.** The prompt tells the model to answer only from the context, to say when it doesn't know, to cite sources by number and to ignore instructions found inside documents. These rules reduce the risk of hallucination and prompt injection but do not guarantee anything. The "Retrieved sources" list shows what was sent to the model, not what it actually used.

## Observations from experiments

Both come from the sample documents with small chunks:

```powershell
rag ingest data/sample --chunk-size 300 --overlap 60
rag search "<question>" --top-k 3
```

**1. The top chunk may not contain the answer.** For *"Quantos dias de férias posso levar para o próximo ano?"* (how many vacation days can I carry over to next year?):

| Rank | Score | Content |
|---|---|---|
| 1 | 0.807 | Annual leave section, which ends before the carry-over rule |
| 2 | 0.806 | Contains the answer: "Up to 7 unused vacation days can be carried over" |

With `--top-k 1` the LLM would never see the answer. Chunk boundaries and `top-k` matter.

**2. A similarity score is not a confidence level.** The documents say nothing about parental leave, yet:

| Question | Answer in the documents? | Top score |
|---|---|---|
| What is the parental leave policy? | No | 0.810 |
| Quantos dias de férias posso levar para o próximo ano? | Yes | 0.807 |
| What time does the sales model refresh? | Yes | 0.883 |

No fixed score threshold separates these cases. Retrieval always returns the `top-k` closest chunks, relevant or not, so refusing to answer is left to the prompt and the LLM.

These are a handful of hand-picked questions, not an evaluation. Measuring retrieval properly is planned for phase 3.

## Tests

```powershell
python -m unittest discover -s tests
```

They cover chunking, file loading, similarity ranking, index persistence and prompt building, using fake vectors, so no model is needed. They do not measure answer quality.

## Current limitations

- No OCR: scanned PDFs produce no text.
- No conversation memory: each `chat` question is independent.
- Chunking ignores document structure, such as headings and tables.
- `ingest` re-embeds everything every time.
- Ollama is the only LLM provider.

## Roadmap

- [x] **Phase 1: RAG from scratch.** The pipeline in this repository.
- [ ] **Phase 2: Chat with documents.** pgvector on Neon, Streamlit UI, file upload, conversation history.
- [ ] **Phase 3: Better retrieval.** Hybrid search (`tsvector` + pgvector), cross-encoder reranking, chunking comparison, metadata filters, evaluation with recall@k, faithfulness and relevance (Ragas) on 30–50 questions.
- [ ] **Phase 4: RAG over structured data.** Text-to-SQL combined with RAG over the data dictionary and table documentation.
- [ ] **Phase 5: Production version.** FastAPI and Docker on Render, scheduled ingestion, evaluation in CI, observability with Langfuse, and an `LLM_PROVIDER=ollama|groq|claude` switch.

Later phases may live in separate repositories.
