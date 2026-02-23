"""Embed: generate embeddings for documents and queries."""
from sentence_transformers import SentenceTransformer

from rag_full.config import settings
from rag_full.ingest import Document


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load the sentence-transformers embedding model."""
    return SentenceTransformer(model_name or settings.embedding_model)


def embed_documents(
    documents: list[Document],
    model: SentenceTransformer | None = None,
) -> list[list[float]]:
    """Embed a list of documents. Returns list of vectors."""
    model = model or get_embedding_model()
    texts = [d.content for d in documents]
    return model.encode(texts, show_progress_bar=len(texts) > 10).tolist()


def embed_query(query: str, model: SentenceTransformer | None = None) -> list[float]:
    """Embed a single query string."""
    model = model or get_embedding_model()
    return model.encode([query], show_progress_bar=False)[0].tolist()
