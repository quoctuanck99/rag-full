"""Prompt: build context from retrieved chunks and call LLM."""
import os
from typing import Sequence

from openai import OpenAI

from rag_full.config import settings
from rag_full.retrieve import RetrievedChunk


SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question using only the provided context. If the context does not contain enough information, say so. Do not make up facts."""


def build_context(chunks: Sequence[RetrievedChunk], max_tokens: int = 2000) -> str:
    """Build context string from retrieved chunks, respecting a token budget."""
    # Simple char-based approx: ~4 chars per token
    max_chars = max_tokens * 4
    parts = []
    total = 0
    for c in chunks:
        block = f"[Source: {c.source}]\n{c.content}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts) if parts else ""


def build_messages(
    query: str,
    chunks: Sequence[RetrievedChunk],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict]:
    """Build OpenAI-style messages with context."""
    context = build_context(chunks)
    user_content = f"""Use the following context to answer the question.

Context:
{context}

Question: {query}

Answer:"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def generate(
    query: str,
    chunks: Sequence[RetrievedChunk],
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Call OpenAI API to generate an answer given query and retrieved chunks."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return "[No OPENAI_API_KEY set. Set it to use the LLM.]"
    client = OpenAI(api_key=api_key)
    messages = build_messages(query, chunks)
    resp = client.chat.completions.create(
        model=model or settings.llm_model,
        messages=messages,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens or settings.max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()
