# rag-terminal

Retrieval-Augmented Generation **from scratch**, in the terminal. No LangChain, no LlamaIndex, no vector database: just Python, [sentence-transformers](https://sbert.net/) and NumPy, plus [pypdf](https://pypdf.readthedocs.io/) to read PDFs and [Ollama](https://ollama.com/) to run the LLM locally. It costs nothing to run.

The goal is to understand every piece of a RAG pipeline before reaching for tools that hide them.

"No framework" describes this version only. The same pipeline is also rebuilt with LangChain in [`langchain_version/`](langchain_version/README.md), with a [comparison of the two](langchain_version/COMPARISON.md).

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

**Embedding model: `intfloat/multilingual-e5-small`.** It is small enough for a CPU and multilingual, so a question in Portuguese can retrieve an English document when the whole corpus is English. That stops being reliable when the corpus mixes languages (see experiment 3 below). An English-only model such as `bge-small-en` would not be a good fit at all. E5 models expect `query:` and `passage:` prefixes, which the embedder adds.

**Chunking: 1000 characters with 200 overlap.** A deliberately simple baseline to compare other strategies against. The size is a starting point, not a tuned value. The model truncates input beyond 512 tokens without raising an error, so `ingest` counts tokens and warns when a chunk is too long. Characters are only a proxy for tokens.

**PDFs are chunked page by page.** Every chunk has exactly one page to cite. The cost is that a passage spanning two pages gets split.

**Vector store: a NumPy matrix.** Vectors are normalized to length 1, so cosine similarity is a single matrix-vector product. Exact brute-force search is enough for a few thousand chunks and keeps the math visible. A vector database comes in the next phase.

**Grounding.** The prompt tells the model to answer only from the context, to say when it doesn't know, to cite sources by number and to ignore instructions found inside documents. These rules reduce the risk of hallucination and prompt injection but do not guarantee anything. The "Retrieved sources" list shows what was sent to the model, not what it actually used.

## Observations from experiments

The first two come from the three sample documents with small chunks:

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

With this model and these documents, no fixed score threshold separates these cases. Retrieval always returns the `top-k` closest chunks, relevant or not, so refusing to answer is left to the prompt and the LLM.

**3. In a mixed-language corpus, the question's language matters.** After adding two real PDFs in Portuguese (a travel-insurance policy and a résumé), the index grew to 68 chunks (300/60). *"Quantos dias de férias posso levar para o próximo ano?"* now ranked the right chunk **25th** with `multilingual-e5-small`, behind insurance table fragments, so the LLM only saw insurance text and correctly answered that it didn't know. The same question in English ranked it 1st. Retrieval failed, not generation.

To compare embedding models, I asked 7 questions about the sample documents, each in Portuguese and in English, and recorded the rank of the chunk containing the answer:

| Model | Dimensions | Size in HF cache | Portuguese: right chunk 1st | Portuguese: worst rank | English: right chunk 1st | Indexing 68 chunks | One query |
|---|---|---|---|---|---|---|---|
| `multilingual-e5-small` | 384 | 471 MB | 5 / 7 | 25 | 7 / 7 | 2.1 s | 45 ms |
| `multilingual-e5-base` | 768 | 1.1 GB | 5 / 7 | 21 | 7 / 7 | 6.9 s | 49 ms |
| `multilingual-e5-large` | 1024 | 2.2 GB | 5 / 7 | 8 | 7 / 7 | 23.8 s | 142 ms |
| `bge-m3` | 1024 | 4.3 GB | **7 / 7** | **1** | 7 / 7 | 23.8 s | 166 ms |

- Every model was perfect in English. The Portuguese misses were always the same two questions, about vacation and about business trips, which are also close in topic to the travel-insurance PDF. So the failure combines language and topic overlap; I did not test the two separately.
- Larger E5 models moved the right chunk closer to the top (25th to 8th, 13th to 5th) but not into the default top 4. Only `bge-m3` fixed it.
- Timings are single runs on CPU with the model already cached. Scores are not comparable across models (`bge-m3` scored the right chunk 0.64, E5 models around 0.8). Use ranks, not scores.
- `bge-m3` needs no `query:`/`passage:` prefixes, and the code only adds them for E5 models. Try it with `rag ingest <folder> --model BAAI/bge-m3`. The index remembers its model, so queries use the same one.

The default stays `multilingual-e5-small` for now.

**4. A better retriever changes the final answer, with the same LLM.** Using the same 68-chunk corpus, `qwen2.5:7b` and the default `top_k` of 4, I asked 5 questions in Portuguese with an index built by each embedding model (one run per question):

| Question | `e5-small` | `bge-m3` |
|---|---|---|
| Vacation days to carry over | Said it didn't know | Correct (7 days) |
| Meal reimbursement limit | Said it didn't know | Correct (62 USD per day) |
| Refresh time of the sales model | Correct | Correct |
| Parental leave policy (not in the documents) | Said it didn't know | Said it didn't know |
| Total insurance premium (in a PDF) | Correct (R$ 60,82) | Correct (R$ 60,82) |

- With `e5-small`, the 4 chunks sent for the two failed questions were all from the insurance PDF. The LLM was right to say it didn't know: retrieval failed, not generation.
- For the vacation question, `e5-small` answered in English even though the question and the context were in Portuguese, despite the prompt asking for the question's language.
- Details I did not verify against the retrieved text: in the `bge-m3` vacation answer, the model said the days expire on April 30 "of the following year", while the document only says April 30. It also explained how the insurance premium is composed.
- On the question without an answer, the model cited `[1][2][3][4]` while saying it didn't know. A citation does not prove the source supports the answer.
- Possible follow-up, from a single unanswerable question: `bge-m3` gave it a top score of 0.45 against 0.65–0.73 for the answerable ones, while `e5-small` gave 0.80 against 0.84–0.90. A score threshold might work with `bge-m3`. One question is not enough to tell.

These are a few hand-written questions over one small corpus, not an evaluation. Measuring retrieval properly is planned for phase 3.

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
- Retrieval is vector-only. Mixed-language corpora can bury the right chunk (see experiment 3). Hybrid search and reranking are planned for phase 3.

## Roadmap

- [x] **Phase 1: RAG from scratch.** The pipeline in this repository.
- [ ] **Phase 2: Chat with documents.** pgvector on Neon, Streamlit UI, file upload, conversation history.
- [ ] **Phase 3: Better retrieval.** Hybrid search (`tsvector` + pgvector), cross-encoder reranking, chunking comparison, metadata filters, evaluation with recall@k, faithfulness and relevance (Ragas) on 30–50 questions.
- [ ] **Phase 4: RAG over structured data.** Text-to-SQL combined with RAG over the data dictionary and table documentation.
- [ ] **Phase 5: Production version.** FastAPI and Docker on Render, scheduled ingestion, evaluation in CI, observability with Langfuse, and an `LLM_PROVIDER=ollama|groq|claude` switch.

Later phases may live in separate repositories.
