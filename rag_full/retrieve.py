"""Retrieve: fetch candidates from index then rerank."""
from typing import NamedTuple

from sentence_transformers import CrossEncoder

from rag_full.config import settings
from rag_full.embed import embed_query, get_embedding_model
from rag_full.index import load_index


class RetrievedChunk(NamedTuple):
    """A retrieved chunk with score and content."""
    content: str
    score: float
    source: str
    chunk_index: int


def retrieve(
    query: str,
    collection_name: str | None = None,
    top_k: int | None = None,
    persist_dir: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top_k chunks from the index (no reranking)."""
    top_k = top_k or settings.top_k
    coll = load_index(collection_name=collection_name, persist_dir=persist_dir)
    model = get_embedding_model()
    q_embedding = embed_query(query, model=model)
    result = coll.query(
        query_embeddings=[q_embedding],
        n_results=min(top_k, coll.count()),
        include=["documents", "metadatas", "distances"],
    )
    if not result["documents"] or not result["documents"][0]:
        return []
    # Chroma returns L2 distance; lower is better. Convert to similarity-like score (negative distance).
    chunks = []
    for i, doc in enumerate(result["documents"][0]):
        meta = (result["metadatas"][0] or [{}])[i] or {}
        dist = (result["distances"][0] or [0])[i] or 0
        score = -dist  # higher is better for display
        chunks.append(
            RetrievedChunk(
                content=doc,
                score=float(score),
                source=meta.get("source", ""),
                chunk_index=meta.get("chunk_index", 0),
            )
        )
    return chunks


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int | None = None,
    model_name: str | None = None,
) -> list[RetrievedChunk]:
    """Rerank chunks with a cross-encoder. Returns top_k."""
    if not chunks:
        return []
    top_k = top_k or settings.rerank_top_k
    model_name = model_name or settings.reranker_model
    model = CrossEncoder(model_name)
    pairs = [(query, c.content) for c in chunks]
    scores = model.predict(pairs)
    indexed = list(zip(chunks, scores, strict=False))
    indexed.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in indexed[:top_k]]


def retrieve_and_rerank(
    query: str,
    collection_name: str | None = None,
    top_k: int | None = None,
    rerank_top_k: int | None = None,
    persist_dir: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top_k candidates, then rerank to rerank_top_k."""
    chunks = retrieve(
        query,
        collection_name=collection_name,
        top_k=top_k or settings.top_k,
        persist_dir=persist_dir,
    )
    return rerank(
        query,
        chunks,
        top_k=rerank_top_k or settings.rerank_top_k,
    )
