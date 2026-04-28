import json
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from research_assistant.agents.critic import CriticAgent
from research_assistant.agents.query_planner import QueryPlannerAgent
from research_assistant.agents.retriever import RetrieverAgent
from research_assistant.agents.summarizer import SummarizerAgent
from research_assistant.config import config
from research_assistant.models.research_output import ResearchReport
from research_assistant.utils.ollama_client import OllamaClient
from research_assistant.utils.vector_store import VectorStore

console = Console()


def build_pipeline() -> tuple[OllamaClient, QueryPlannerAgent, RetrieverAgent, SummarizerAgent, CriticAgent]:
    """Initialise Ollama and all four agents. Exits if Ollama is unreachable."""
    ollama = OllamaClient()
    if not ollama.is_available():
        console.print("[red]Ollama is not running. Start it with: ollama serve[/red]")
        sys.exit(1)

    vector_store = VectorStore(ollama)
    return (
        ollama,
        QueryPlannerAgent(ollama),
        RetrieverAgent(vector_store),
        SummarizerAgent(ollama),
        CriticAgent(ollama),
    )


def run_research(query: str, save_output: bool = True) -> ResearchReport:
    """Run the full four-agent pipeline and return a ResearchReport."""
    ollama, planner, retriever, summarizer, critic = build_pipeline()

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        t1 = progress.add_task("[cyan]Query Planner[/cyan] decomposing question...", total=None)
        plan = planner.plan(query)
        progress.update(t1, description=f"[green]Query Planner[/green] → {len(plan.sub_queries)} sub-queries")
        progress.stop_task(t1)

        t2 = progress.add_task("[cyan]Retriever[/cyan] fetching sources...", total=None)
        citations = retriever.retrieve(plan)
        progress.update(t2, description=f"[green]Retriever[/green] → {len(citations)} sources")
        progress.stop_task(t2)

        t3 = progress.add_task("[cyan]Summarizer[/cyan] synthesizing notes...", total=None)
        notes = summarizer.summarize(plan, citations)
        progress.update(t3, description=f"[green]Summarizer[/green] → {len(notes)} research notes")
        progress.stop_task(t3)

        t4 = progress.add_task("[cyan]Critic[/cyan] evaluating research...", total=None)
        critique = critic.critique(plan, notes)
        progress.update(t4, description=f"[green]Critic[/green] → confidence {critique.confidence_score:.0%}")
        progress.stop_task(t4)

    summary_prompt = f"""Synthesize these research notes into a cohesive executive summary (3-5 paragraphs):

Query: {query}

Notes:
""" + "\n\n".join(f"{n.topic}: {n.content}" for n in notes)

    summary = ollama.generate(summary_prompt, system="You are a research synthesizer. Write a clear, concise executive summary.")

    report = ResearchReport(
        query=query,
        query_plan=plan,
        notes=notes,
        summary=summary,
        critique=critique,
    )

    _print_report(report)

    if save_output:
        _save_report(report)

    return report


def _print_report(report: ResearchReport) -> None:
    console.print()
    console.print(Panel(f"[bold blue]{report.query}[/bold blue]", title="Research Report", expand=False))

    console.print("\n[bold]Query Plan[/bold]")
    for i, sq in enumerate(report.query_plan.sub_queries, 1):
        console.print(f"  {i}. {sq}")

    console.print("\n[bold]Research Notes[/bold]")
    for note in report.notes:
        console.print(Panel(
            Markdown(f"**Key Points**\n" + "\n".join(f"- {p}" for p in note.key_points) + f"\n\n{note.content}"),
            title=f"[cyan]{note.topic}[/cyan] (confidence: {note.confidence:.0%})",
        ))

    console.print(Panel(Markdown(report.summary), title="[bold green]Executive Summary[/bold green]"))

    table = Table(title="Citations", show_lines=True)
    table.add_column("Source", style="cyan", max_width=40)
    table.add_column("URL", style="blue", max_width=50)
    table.add_column("Relevance", justify="right")
    for c in report.all_citations():
        table.add_row(c.source, c.url or "—", f"{c.relevance_score:.0%}")
    console.print(table)

    console.print(Panel(
        f"[bold]Strengths:[/bold] {', '.join(report.critique.strengths)}\n"
        f"[bold]Gaps:[/bold] {', '.join(report.critique.missing_aspects)}\n\n"
        f"{report.critique.recommendation}",
        title=f"[bold yellow]Critic Review[/bold yellow] (overall confidence: {report.critique.confidence_score:.0%})",
    ))


def _save_report(report: ResearchReport) -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    slug = report.query[:40].replace(" ", "_").lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{slug}_{ts}.json"
    path.write_text(report.model_dump_json(indent=2))
    console.print(f"\n[dim]Report saved → {path}[/dim]")


def index_documents(docs_dir: str = "./data/documents") -> None:
    ollama = OllamaClient()
    if not ollama.is_available():
        console.print("[red]Ollama is not running.[/red]")
        sys.exit(1)

    store = VectorStore(ollama)
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        console.print(f"[red]Directory not found: {docs_dir}[/red]")
        sys.exit(1)

    supported = {".pdf", ".txt", ".md"}
    files = [f for f in docs_path.iterdir() if f.suffix in supported]
    if not files:
        console.print(f"[yellow]No supported files found in {docs_dir}[/yellow]")
        return

    for f in files:
        console.print(f"Indexing [cyan]{f.name}[/cyan]...")
        chunks = store.add_file(f)
        console.print(f"  → {chunks} chunks indexed")

    console.print(f"\n[green]Done. Total chunks in store: {store.count()}[/green]")


def app() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="AI Research Assistant (Multi-Agent RAG)")
    sub = parser.add_subparsers(dest="command")

    research_cmd = sub.add_parser("research", help="Run a research query")
    research_cmd.add_argument("query", nargs="+", help="Research question")
    research_cmd.add_argument("--no-save", action="store_true", help="Don't save output to file")

    index_cmd = sub.add_parser("index", help="Index local documents into vector store")
    index_cmd.add_argument("--dir", default="./data/documents", help="Directory with documents")

    sub.add_parser("config", help="Show current configuration")

    args = parser.parse_args()

    if args.command == "research":
        run_research(" ".join(args.query), save_output=not args.no_save)
    elif args.command == "index":
        index_documents(args.dir)
    elif args.command == "config":
        console.print_json(json.dumps({
            "ollama_model": config.ollama_model,
            "embedding_model": config.embedding_model,
            "ollama_base_url": config.ollama_base_url,
            "web_search_enabled": config.web_search_enabled,
            "max_retrieval_docs": config.max_retrieval_docs,
        }))
    else:
        parser.print_help()


if __name__ == "__main__":
    app()
