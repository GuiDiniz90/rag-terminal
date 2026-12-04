# From scratch vs LangChain: results

What changes when the same pipeline is rebuilt with LangChain? Everything else is held constant: same documents, same chunk size (300) and overlap (60), same embedding model, same prompt, same LLM (`qwen2.5:7b`, temperature 0.1).

These are 14 questions written by me over two small corpora, plus a few end-to-end answers. They show tendencies, not which version is better. A proper evaluation is planned for phase 3 of the main README.

## Method

The comparison changes one thing at a time:

| Round | Chunks | Embeddings and search | What a difference shows |
|---|---|---|---|
| A | from scratch | from scratch | reference |
| B | from scratch | LangChain | effect of the embeddings wrapper and the vector store |
| C | LangChain | LangChain | additional effect of the text splitter |

- **Questions:** 7 facts from `data/sample/`, each asked in Portuguese and in English (14 questions), plus one question that no document answers.
- **Right answer:** a short text chosen from the documents before running anything. A question is scored by the rank of the best chunk that contains it.
- **Corpora:** `data/sample/` alone (3 fictional English documents, 8 or 9 chunks), and `data/` (the same plus two real PDFs in Portuguese that are not in this repository: a travel-insurance policy and a résumé, 68 chunks).
- **Embedding models:** `intfloat/multilingual-e5-small` (the project default) and `BAAI/bge-m3`.

Reproduce from the repository root, with the LangChain virtualenv active. The script imports both versions, so install the original into that environment first (`pip install -e scratch_version --no-deps`):

```powershell
python langchain_version/compare.py --folder data/sample --models intfloat/multilingual-e5-small BAAI/bge-m3
python langchain_version/compare.py --folder data --models intfloat/multilingual-e5-small BAAI/bge-m3
```

The second command needs your own documents in `data/docs/`, so its numbers will differ.

## Retrieval

Questions where the right chunk ranked first, out of 7 per language:

| Corpus | Model | Round | Portuguese | English |
|---|---|---|---|---|
| samples only | e5-small | A | 5 | 7 |
| samples only | e5-small | B | 5 | 7 |
| samples only | e5-small | C | 7 | 7 |
| samples only | bge-m3 | A, B, C | 7 | 7 |
| mixed | e5-small | A | 4 | 7 |
| mixed | e5-small | B | 4 | 7 |
| mixed | e5-small | C | 5 | 7 |
| mixed | bge-m3 | A, B, C | 7 | 7 |

Rank of the right chunk, only for the questions that differ between rounds (all in Portuguese, all with e5-small):

| Corpus | Question | A | B | C |
|---|---|---|---|---|
| samples only | vacation days to carry over | 2 | 2 | 1 |
| samples only | deadline to submit an expense report | 3 | 3 | 1 |
| mixed | vacation days to carry over | 28 | 28 | 25 |
| mixed | meal reimbursement limit | 15 | 15 | 13 |
| mixed | deadline to submit an expense report | 31 | 31 | 1 |

For the question with no answer in the documents, the best score was about the same in every round (for example 0.798, 0.798 and 0.799 in Portuguese with e5-small on the mixed corpus).

### What explains the differences

- **A and B are the same.** Given the same chunks, the LangChain embeddings and vector store produced the same scores as the from-scratch code, within 2e-7 (float rounding). Whether to use LangChain for these two pieces makes no difference to retrieval here.
- **C differs because the splitter cuts differently.** The original splits at whitespace; LangChain's `RecursiveCharacterTextSplitter` prefers paragraph and line breaks. For the expense deadline, the original chunks mix the document title and the meal rule with the start of the rule, or begin in the middle of the sentence and end with another section. The LangChain chunk holds the whole rule under its heading.
- **Partly tested.** I scored the Portuguese question against variants of the original chunk with e5-small. Removing the unrelated meal text raised the score from 0.796 to 0.812, and the LangChain chunk scored 0.833. So unrelated text in the chunk explains some of the gap, not all of it. The rest is probably the extra text of the rule in the LangChain chunk, which I did not isolate.
- **bge-m3 hid the splitter difference.** It ranked every right chunk first in all rounds, so there was nothing left for the splitter to change on these questions.
- **Splitters are not always better.** The LangChain splitter also left a heading at the end of a chunk (`## Submitting expenses`), separated from the text it introduces.

## End-to-end answers

Same 6 Portuguese questions asked with both versions on the mixed corpus, `top_k` of 3, one run each. "Correct" means the answer matches the document, or the model says it doesn't know when no document answers.

| Question | e5-small, from scratch | e5-small, LangChain | bge-m3, from scratch | bge-m3, LangChain |
|---|---|---|---|---|
| Vacation days to carry over | Didn't know | Didn't know | Correct | Correct |
| Meal reimbursement limit | Didn't know | Didn't know | Correct | Correct |
| Deadline for expense reports | Didn't know | **Correct** | Correct | Correct |
| Refresh time of the sales model | Correct | Correct | Correct | Correct |
| Parental leave (no answer) | Correct | Correct | Correct | Correct |
| Total insurance premium | Correct | Correct | Correct | Correct |
| **Correct answers** | 3 of 6 | 4 of 6 | 6 of 6 | 6 of 6 |

The only answer that depends on the version is the expense deadline with e5-small, which matches its retrieval ranks (31st vs 1st). The other failures come from the embedding model, not from the framework.

Things the model did that no table captures:

- **Wrong language.** Both bge-m3 answers to the vacation question were written in **Chinese**, although the question and the context were in Portuguese and the prompt asks for the question's language. The facts were right. In an earlier run with bge-m3 the same question was answered in Portuguese, so the behavior varies from run to run. The e5-small answer from scratch was in English.
- **Added detail.** Three of four answers about the sales model said it refreshes "every night". The document says "every day at 05:30 UTC".
- **Citations on refusals.** When the model said it didn't know, it still cited sources such as `[1][2][3]`. A citation does not show that the source supports the answer.
- **Premium breakdown.** One bge-m3 answer broke the total into R$ 60,59 plus R$ 0,23 of tax. The figures match a chunk of the PDF I saw in an earlier run (60,59 + 0,23 = 60,82), but I did not check the chunk retrieved in this run.

## Takeaways

1. For retrieval, **the embedding model mattered much more than the framework**: switching to bge-m3 fixed what no splitter change did.
2. **Swapping the embeddings wrapper and the vector store for LangChain changed nothing measurable.** The splitter is the piece that changes behavior.
3. Chunking effects show up with a weaker embedding model, in a noisier corpus, and in a language the model handles less well, and can disappear with a stronger model.
4. A wrong answer can come from retrieval, from generation, or from both. Showing the retrieved chunks and the prompt is what lets you tell them apart.
