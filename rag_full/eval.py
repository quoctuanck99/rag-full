"""Eval: evaluate RAG outputs (faithfulness, relevance, answer correctness)."""
import os
from typing import NamedTuple

from openai import OpenAI


class EvalResult(NamedTuple):
    """Single evaluation result."""
    faithfulness: float  # 0-1, is answer grounded in context?
    relevance: float      # 0-1, does answer address the question?
    score: float         # average of the two (or custom)


def _llm_grade(
    question: str,
    context: str,
    answer: str,
    criterion: str,
    model: str = "gpt-4o-mini",
) -> float:
    """Use LLM to grade 0-1 for a given criterion."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return 0.0
    client = OpenAI(api_key=api_key)
    prompt = f"""You are an evaluator. Rate the following from 0.0 to 1.0.

Criterion: {criterion}

Question: {question}

Context (retrieved passages):
{context[:3000]}

Model answer: {answer}

Respond with ONLY a single number between 0.0 and 1.0 (e.g. 0.85)."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0,
        )
        text = (resp.choices[0].message.content or "0").strip()
        # Parse first number
        for word in text.replace(",", ".").split():
            try:
                v = float(word)
                return max(0.0, min(1.0, v))
            except ValueError:
                continue
    except Exception:
        pass
    return 0.0


def evaluate(
    question: str,
    context: str,
    answer: str,
    model: str = "gpt-4o-mini",
) -> EvalResult:
    """Compute faithfulness and relevance scores for a (question, context, answer) triple."""
    faithfulness = _llm_grade(
        question, context, answer,
        criterion="Faithfulness: Is the answer fully supported by the context? No hallucination.",
        model=model,
    )
    relevance = _llm_grade(
        question, context, answer,
        criterion="Relevance: Does the answer directly address the question?",
        model=model,
    )
    score = (faithfulness + relevance) / 2
    return EvalResult(faithfulness=faithfulness, relevance=relevance, score=score)


def evaluate_rag_run(
    question: str,
    retrieved_chunks: list,
    answer: str,
    model: str = "gpt-4o-mini",
) -> EvalResult:
    """Build context from retrieved chunks and run full eval."""
    context = "\n\n".join(getattr(c, "content", str(c)) for c in retrieved_chunks)
    return evaluate(question, context, answer, model=model)
