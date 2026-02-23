"""End-to-end pipeline: ingest → embed → index → retrieve → rerank → prompt → eval."""
from pathlib import Path
from typing import NamedTuple

from rag_full.config import settings
from rag_full.ingest import ingest_documents
from rag_full.index import build_index, load_index
from rag_full.retrieve import retrieve_and_rerank, RetrievedChunk
from rag_full.prompt import generate
from rag_full.eval import evaluate_rag_run, EvalResult


class RAGResponse(NamedTuple):
    """Full RAG response with chunks and optional eval."""
    answer: str
    chunks: list[RetrievedChunk]
    eval_result: EvalResult | None = None


def run_ingest_and_index(
    data_dir: Path | None = None,
    index_dir: Path | None = None,
    collection_name: str | None = None,
) -> int:
    """Ingest documents, embed, and build index. Returns number of chunks indexed."""
    data_dir = data_dir or settings.data_dir
    docs = ingest_documents(data_dir)
    if not docs:
        return 0
    build_index(
        docs,
        collection_name=collection_name or settings.index_name,
        persist_dir=index_dir or settings.index_dir,
    )
    return len(docs)


def run_query(
    query: str,
    collection_name: str | None = None,
    top_k: int | None = None,
    rerank_top_k: int | None = None,
    run_eval: bool = False,
) -> RAGResponse:
    """Retrieve, rerank, generate answer; optionally run eval."""
    chunks = retrieve_and_rerank(
        query,
        collection_name=collection_name,
        top_k=top_k or settings.top_k,
        rerank_top_k=rerank_top_k or settings.rerank_top_k,
        persist_dir=str(settings.index_dir),
    )
    answer = generate(query, chunks)
    eval_result = None
    if run_eval and chunks:
        eval_result = evaluate_rag_run(query, chunks, answer)
    return RAGResponse(answer=answer, chunks=chunks, eval_result=eval_result)


def ensure_index(data_dir: Path | None = None) -> bool:
    """If index is empty or missing, run ingest and index. Returns True if index is ready."""
    index_dir = settings.index_dir
    coll_name = settings.index_name
    try:
        coll = load_index(collection_name=coll_name, persist_dir=index_dir)
        if coll.count() > 0:
            return True
    except Exception:
        pass
    n = run_ingest_and_index(data_dir=data_dir, index_dir=index_dir, collection_name=coll_name)
    return n > 0
