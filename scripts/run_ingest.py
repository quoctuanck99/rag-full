#!/usr/bin/env python3
"""Build index from data/ (ingest → embed → index)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rag_full.pipeline import run_ingest_and_index
from rag_full.config import settings

console = Console()


def main() -> None:
    data_dir = Path(__file__).parent.parent / "data"
    n = run_ingest_and_index(data_dir=data_dir)
    console.print(f"Indexed [green]{n}[/] chunks into [bold]{settings.index_dir}/{settings.index_name}[/].")


if __name__ == "__main__":
    main()
