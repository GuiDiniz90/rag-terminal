# Plano: versão com LangChain

## Objetivo

Refazer o mesmo pipeline com LangChain e comparar com a versão feita do zero.
A pergunta a responder no final: **o que o framework faz por mim, o que ele esconde e quando vale usar?**

## Escopo

**Dentro:** `ingest`, `search` e `ask` (com `--show-prompt`), testes, comparação e README.

**Fora:** histórico de conversa (o `chat` sem memória entrou depois, na Etapa 4.5), interface, banco vetorial externo, reranking, outros provedores de LLM, agentes e LangGraph.

## O que fica igual

| Item | Valor |
|---|---|
| Documentos | `data/sample/` |
| Embeddings | `intfloat/multilingual-e5-small`, com prefixos `query: ` e `passage: ` |
| LLM | `qwen2.5:7b` no Ollama, `temperature=0.1`, `num_ctx=8192` |
| Chunking | 1000 caracteres, overlap 200 |
| Recuperação | similaridade de cosseno, `top_k=4` |
| Prompt | mesmo texto de `scratch_version/src/rag_terminal/prompt.py`, mesma numeração das fontes |

## Estrutura

```
langchain_version/
├── pyproject.toml          # dependências próprias, comando `rag-lc`
├── README.md               # em inglês
├── src/rag_langchain/
│   ├── __init__.py
│   ├── ingestion.py        # carregar e dividir
│   ├── retrieval.py        # embeddings e vector store
│   ├── generation.py       # prompt, LLM e chain
│   └── cli.py
├── compare.py              # roda a busca nas duas versões
└── tests/
```

- A versão LangChain **não importa** nada de `rag_terminal`. Só o `compare.py` importa as duas.
- Ambiente separado em `langchain_version/.venv` (já ignorado pelo `.gitignore`).
- Índice em `.index-lc/` (dentro de `langchain_version/`, depois da reorganização do repositório). **Adicionar ao `.gitignore`.**
- Os comandos rodam de dentro da pasta da versão; os documentos compartilhados ficam em `../data`.
- `compare.py` precisa da versão original instalada neste ambiente: `pip install -e ../scratch_version --no-deps`.

## Dependências

| Pacote | Para quê | Versão verificada em 2026-12-01 |
|---|---|---|
| `langchain-core` | `Document`, prompt, vector store, chain | 1.8.5 |
| `langchain-text-splitters` | chunking | 1.2.0 |
| `langchain-huggingface` | embeddings | 1.3.0 |
| `langchain-ollama` | LLM | 1.2.0 |
| `sentence-transformers` | roda o modelo de embeddings | a mesma da versão original |
| `pypdf` | ler PDFs | a mesma da versão original |

O pacote `langchain` não é necessário para este escopo. O `pip install --dry-run` encontrou uma
combinação instalável no Python 3.14.

## Pontos de atenção (lidos no código-fonte dos pacotes)

1. **`langchain-community` está sendo descontinuado.** Não usar `PyPDFLoader` nem `TextLoader`.
   Escrever um loader curto com `pathlib` e `pypdf` que devolva `Document`, com `source` e `page`
   (começando em 1) nos metadados.
2. **Prefixos do E5.** Passar `encode_kwargs={"prompt": "passage: "}` e
   `query_encode_kwargs={"prompt": "query: "}`. Se `query_encode_kwargs` ficar vazio, a pergunta
   usa o `encode_kwargs` e recebe o prefixo errado, sem erro.
3. **Quebras de linha.** `HuggingFaceEmbeddings` troca `\n` por espaço antes de gerar os vetores.
   A versão original não faz isso. **Testado na Etapa 2: não faz diferença com o modelo E5.** O
   tokenizer gerou os mesmos tokens com `\n` e com espaço em todos os chunks dos documentos de
   exemplo (1000/200 e 300/60), e os vetores das duas versões foram iguais nos textos testados.
   Com outro modelo, precisa ser testado de novo.
4. **Splitter.** `RecursiveCharacterTextSplitter` tenta cortar em `\n\n`, depois `\n`, depois
   espaço. O original corta em espaços. Os chunks podem mudar.
5. **Persistência.** `InMemoryVectorStore` tem `dump` e `load`, mas não registra qual modelo gerou
   o índice. Salvar o nome do modelo em um arquivo ao lado.

## Etapas

Um commit por etapa. Só avançar quando o critério de pronto for cumprido.

### 0. Preparação
- [x] Criar `pyproject.toml`, a pasta do pacote e o ambiente; ignorar `.index-lc/`.
- [x] Na raiz: `python -m venv langchain_version/.venv`, ativar e rodar
      `pip install -e . -e ./langchain_version` (as duas versões, para o `compare.py`).

**Pronto quando:** os imports funcionam e os testes originais continuam passando.
**Aprender:** como o LangChain se divide em vários pacotes.

### 1. Carregar e dividir (`ingestion.py`)
- [x] Loader para `.md`, `.txt` e `.pdf`.
- [x] `RecursiveCharacterTextSplitter` com 1000/200.
- [x] Testes: metadados de fonte e página; chunks dentro do tamanho.

**Pronto quando:** dá para imprimir os chunks e compará-los com o `scratch_version/.index/chunks.json`
(gerar os dois com `--chunk-size 300 --overlap 60`).
**Aprender:** o objeto `Document` e como o splitter decide onde cortar.

### 2. Embeddings e busca (`retrieval.py`, `rag-lc ingest` e `search`)
- [x] `HuggingFaceEmbeddings` com os dois prefixos.
- [x] `InMemoryVectorStore`, com `dump`, `load` e o nome do modelo salvo.
- [x] `similarity_search_with_score` para mostrar os scores.
- [x] Testes com `DeterministicFakeEmbedding`, sem baixar modelo: salvar, carregar, `top_k`.
- [x] Teste: os prefixos certos chegam ao modelo na pergunta e nos documentos.

**Pronto quando:** `rag-lc search` mostra fonte, score e texto.
**Aprender:** o que `Embeddings` e `VectorStore` escondem em relação a `embedder.py` e `store.py`.

### 3. Resposta (`generation.py`, `rag-lc ask`)
- [x] `ChatPromptTemplate` com o mesmo prompt.
- [x] `ChatOllama` com os mesmos parâmetros e as variáveis `OLLAMA_MODEL` e `OLLAMA_URL`.
- [x] Chain: `prompt | llm | StrOutputParser()`, com `.stream()`.
- [x] `--show-prompt` e lista de fontes recuperadas.
- [x] Mensagem clara se o Ollama estiver desligado ou o modelo não existir.
- [x] Teste da chain com um modelo falso do `langchain-core`.

**Pronto quando:** `rag-lc ask` responde com o Ollama real e o prompt exibido equivale ao original.
**Aprender:** o operador `|` (LCEL). Buscar fora da chain no começo, para os trechos ficarem visíveis.

### 4. Comparação (`compare.py`)

Perguntas: 7 fatos dos documentos de exemplo, cada um em português e em inglês, mais uma pergunta
sem resposta. Para cada uma, o texto da resposta certa é definido antes de rodar. Corpora: só os
documentos de exemplo e o corpus misto com PDFs reais. Modelos: `e5-small` e `bge-m3` (ampliação
combinada depois do plano original). Mudar uma coisa por vez, com 300/60 e `top_k=3`:

| Rodada | Chunks | Embeddings e busca | O que a diferença mostra |
|---|---|---|---|
| A | originais | originais | referência |
| B | originais | LangChain | efeito do wrapper de embeddings e do store |
| C | LangChain | LangChain | efeito adicional do splitter |

- [x] Registrar posição do trecho correto e score. Para a pergunta sem resposta, só o maior score.
- [x] A e B devem coincidir, porque os vetores foram iguais na Etapa 2. Se diferirem, investigar.
- [x] Rodar `ask` nas duas versões com as mesmas perguntas e anotar as respostas, incluindo se o
      modelo diz que não sabe sobre licença parental.

**Pronto quando:** há uma tabela de resultados e cada diferença tem causa testada ou está marcada
como não explicada.
Resultados em [`COMPARISON.md`](COMPARISON.md); o script é `compare.py`.
**Aprender:** isolar variáveis. É um ensaio para a avaliação da Fase 3. Poucas perguntas não
permitem concluir qual versão é melhor.

### 4.5. Chat (`rag-lc chat`)
- [x] Mesmo comportamento do `rag chat`: cada pergunta é independente, sem histórico; `exit` sai.
- [x] O índice e o modelo de embeddings são carregados uma vez só.
- [x] `retrieve` e `print_answer` compartilhados com `ask`; teste com modelos falsos.

Ficou de fora de propósito: memória de conversa (`MessagesPlaceholder`, reescrita da pergunta).

### 5. Documentação
- [x] `langchain_version/README.md` em inglês: como rodar, equivalência entre módulos e comparação
      (linhas de código, dependências instaladas, facilidade de depuração, resultados, quando usar).
- [x] Para contar dependências: cada versão instalada sozinha em um ambiente novo (49 contra 73 pacotes).
- [x] README raiz: link para a nova pasta, explicando que "sem framework" vale para a versão original.

**Pronto quando:** alguém consegue rodar a versão LangChain seguindo só o README.
