"""Index: persist embeddings in a vector store (ChromaDB)."""
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_full.config import settings
from rag_full.ingest import Document
from rag_full.embed import get_embedding_model, embed_documents


def get_chroma_client(persist_dir: Path | str | None = None) -> chromadb.PersistentClient:
    """Get a persistent ChromaDB client."""
    path = str(Path(persist_dir or settings.index_dir).resolve())
    return chromadb.PersistentClient(
        path=path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def build_index(
    documents: list[Document],
    collection_name: str | None = None,
    persist_dir: Path | str | None = None,
    embedding_model_name: str | None = None,
) -> chromadb.Collection:
    """Build and persist a vector index from documents."""
    client = get_chroma_client(persist_dir)
    name = collection_name or settings.index_name
    # Remove if exists so we can rebuild
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name=name, metadata={"description": "RAG demo"})
    model = get_embedding_model(embedding_model_name)
    embeddings = embed_documents(documents, model=model)
    ids = [f"doc_{i}" for i in range(len(documents))]
    metadatas = [
        {"source": d.source, "chunk_index": d.chunk_index}
        for d in documents
    ]
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=[d.content for d in documents],
        metadatas=metadatas,
    )
    return collection


def load_index(
    collection_name: str | None = None,
    persist_dir: Path | str | None = None,
) -> chromadb.Collection:
    """Load existing collection from disk."""
    client = get_chroma_client(persist_dir)
    return client.get_collection(collection_name or settings.index_name)
