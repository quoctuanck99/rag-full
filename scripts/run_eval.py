#!/usr/bin/env python3
"""Run evaluation on a list of (question, expected) pairs. Needs OPENAI_API_KEY for LLM judge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from rag_full.config import settings
from rag_full.pipeline import ensure_index, run_query
from rag_full.eval import evaluate_rag_run

console = Console()

# Demo eval set: question -> optional gold (we use LLM faithfulness/relevance only here)
EVAL_QUESTIONS = [
    "What is RAG?",
    "What are embeddings used for in RAG?",
    "Why rerank after retrieval?",
]


def main() -> None:
    data_dir = Path(__file__).parent.parent / "data"
    if not ensure_index(data_dir=data_dir):
        console.print("[red]No index. Run scripts/run_ingest.py first.[/]")
        return

    table = Table(title="RAG Eval (faithfulness + relevance)")
    table.add_column("Question", style="cyan")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Relevance", justify="right")
    table.add_column("Score", justify="right")

    for q in EVAL_QUESTIONS:
        resp = run_query(q, run_eval=False)
        if resp.chunks:
            er = evaluate_rag_run(q, resp.chunks, resp.answer)
            table.add_row(q[:50] + "…" if len(q) > 50 else q, f"{er.faithfulness:.2f}", f"{er.relevance:.2f}", f"{er.score:.2f}")
        else:
            table.add_row(q[:50], "-", "-", "-")

    console.print(table)
    console.print("[dim]Set OPENAI_API_KEY for LLM-based eval.[/]")


if __name__ == "__main__":
    main()
