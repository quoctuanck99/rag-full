# RAG Full — End-to-end RAG demo

Pipeline: **Ingest → Embed → Index → Retrieve → Rerank → Prompt → Eval**.

## Setup

```bash
cd /home/tuankq/source_code/rag-full
python -m venv .venv
source .venv  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Optional: set `OPENAI_API_KEY` for LLM answers and evaluation (LLM-as-judge).

## Data

Put `.txt` files under `data/`. A sample `data/sample.txt` is included. The ingest step will chunk and index all of them.

## Run

**Full demo** (ingest if needed, then run 3 example queries with answers and eval):

```bash
python scripts/run_demo.py
```

**Index only** (ingest + embed + index):

```bash
python scripts/run_ingest.py
```

**Eval only** (run eval on a fixed set of questions):

```bash
python scripts/run_eval.py
```

## Pipeline stages

| Stage    | Module      | Description |
|----------|-------------|-------------|
| Ingest   | `rag_full.ingest` | Load `.txt` from `data/`, chunk with size/overlap |
| Embed    | `rag_full.embed`  | sentence-transformers (e.g. all-MiniLM-L6-v2) |
| Index    | `rag_full.index`  | ChromaDB persistent vector store |
| Retrieve | `rag_full.retrieve` | k-NN retrieval, then cross-encoder rerank |
| Prompt   | `rag_full.prompt` | Build context from top chunks, call OpenAI |
| Eval     | `rag_full.eval`   | Faithfulness + relevance via LLM-as-judge |

## Config

Edit `rag_full/config.py` or use env vars (e.g. `DATA_DIR`, `INDEX_DIR`, `EMBEDDING_MODEL`, `TOP_K`, `RERANK_TOP_K`, `LLM_MODEL`). Defaults:

- `data/` — input documents
- `index/` — ChromaDB persist path
- `all-MiniLM-L6-v2` — embeddings
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — reranker
- `gpt-4o-mini` — LLM (requires `OPENAI_API_KEY`)

## Project layout

```
rag-full/
├── rag_full/
│   ├── config.py    # settings
│   ├── ingest.py    # load + chunk
│   ├── embed.py     # embeddings
│   ├── index.py     # ChromaDB
│   ├── retrieve.py # retrieve + rerank
│   ├── prompt.py    # context + LLM
│   ├── eval.py      # faithfulness / relevance
│   └── pipeline.py  # end-to-end
├── scripts/
│   ├── run_demo.py   # full demo
│   ├── run_ingest.py # build index
│   └── run_eval.py   # run eval set
├── data/
│   └── sample.txt
├── requirements.txt
└── README.md
```
