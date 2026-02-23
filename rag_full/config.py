"""Configuration for the RAG pipeline."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    data_dir: Path = Path("data")
    index_dir: Path = Path("index")
    index_name: str = "rag_demo"

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Retrieval
    top_k: int = 20
    rerank_top_k: int = 5

    # Reranker
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM (OpenAI; set OPENAI_API_KEY)
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    max_tokens: int = 1024

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64


settings = Settings()
