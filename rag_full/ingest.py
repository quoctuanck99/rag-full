"""Ingest: load documents and chunk them for indexing."""
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel

from rag_full.config import settings


class Document(BaseModel):
    """A document chunk with metadata."""
    content: str
    source: str = ""
    chunk_index: int = 0


def load_text_files(data_dir: Path) -> Iterator[tuple[str, str]]:
    """Load .txt files from data_dir. Yields (content, source_path)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return
    for path in sorted(data_dir.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                yield text, str(path)
        except Exception:
            continue


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping chunks by character count."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
        if start >= len(text):
            break
    return chunks


def ingest_documents(
    data_dir: Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Load all texts from data_dir, chunk them, and return Document list."""
    data_dir = Path(data_dir or settings.data_dir)
    docs: list[Document] = []
    chunk_idx = 0
    for content, source in load_text_files(data_dir):
        for i, chunk in enumerate(
            chunk_text(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ):
            docs.append(
                Document(
                    content=chunk,
                    source=source,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1
    return docs
