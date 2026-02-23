#!/usr/bin/env python3
"""Demo: full RAG pipeline — ingest → embed → index → retrieve → rerank → prompt → eval."""
import sys
from pathlib import Path

# Add project root so we can import rag_full
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from rag_full.config import settings
from rag_full.pipeline import ensure_index, run_query, RAGResponse

console = Console()


def main() -> None:
    console.print(Panel("[bold]RAG Demo[/]: Ingest → Embed → Index → Retrieve → Rerank → Prompt → Eval", style="blue"))
    data_dir = Path(__file__).parent.parent / "data"
    if not data_dir.exists() or not list(data_dir.glob("*.txt")):
        console.print("[yellow]No data/ or no .txt files. Add .txt files under data/ and run again.[/]")
        return

    console.print("\n[bold]1. Ingest + Index[/]")
    if not ensure_index(data_dir=data_dir):
        console.print("[red]Index build failed or no documents.[/]")
        return
    console.print("[green]Index ready.[/]")

    # Demo queries
    queries = [
        "What is RAG and how does it work?",
        "Why use reranking?",
        "How do you evaluate a RAG system?",
    ]

    for i, query in enumerate(queries, 1):
        console.print(f"\n[bold]2. Query {i}[/]: {query}")
        resp: RAGResponse = run_query(query, run_eval=True)
        console.print(Panel(Markdown(resp.answer), title="Answer", border_style="green"))
        if resp.chunks:
            console.print(f"[dim]Used {len(resp.chunks)} reranked chunk(s).[/]")
        if resp.eval_result:
            e = resp.eval_result
            console.print(f"[dim]Eval: faithfulness={e.faithfulness:.2f}, relevance={e.relevance:.2f}, score={e.score:.2f}[/]")

    console.print("\n[bold]Done.[/] Run with OPENAI_API_KEY set for LLM and eval.")


if __name__ == "__main__":
    main()
