"""CLI entry point for the Research Memory System."""
import json
import uuid
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from resmem.canonicalization.canonicalizer import Canonicalizer
from resmem.canonicalization.candidate_retriever import CandidateRetriever
from resmem.config import settings
from resmem.decomposition.decomposer import decompose
from resmem.graph.memory_graph import MemoryGraph
from resmem.index.page_index import PageIndex
from resmem.ingestion.citation_parser import extract_citations
from resmem.ingestion.pdf_extractor import extract_pdf
from resmem.ingestion.section_segmenter import segment_sections
from resmem.models.graph import Edge, EdgeType
from resmem.models.unit import EquivalenceDecision, UnitType
from resmem.retrieval.pipeline import RetrievalPipeline
from resmem.storage.database import Database

app = typer.Typer(name="resmem", help="Research Memory System")
console = Console()


def _get_db() -> Database:
    db = Database()
    return db


def _get_full_stack():
    """Initialize all system components."""
    db = _get_db()
    retriever = CandidateRetriever()
    retriever.load()
    graph = MemoryGraph(db)
    graph.load_from_db(db)
    page_index = PageIndex(db, graph)
    canonicalizer = Canonicalizer(db, retriever)
    pipeline = RetrievalPipeline(db, graph, page_index, retriever)
    return db, retriever, graph, page_index, canonicalizer, pipeline


@app.command()
def init():
    """Initialize the database and required directories."""
    settings.ensure_dirs()
    db = _get_db()
    db.init_schema()
    console.print("[green]Database initialized.[/green]")


@app.command()
def ingest(pdf_path: str = typer.Argument(..., help="Path to PDF file")):
    """Ingest a single PDF paper."""
    path = Path(pdf_path)
    if not path.exists():
        console.print(f"[red]File not found: {pdf_path}[/red]")
        raise typer.Exit(1)

    db = _get_db()
    paper = extract_pdf(str(path))
    paper = segment_sections(paper)
    paper.citations = extract_citations(paper.raw_text)
    db.save_paper(paper)

    console.print(f"[green]Ingested:[/green] {paper.title}")
    console.print(f"  Paper ID: {paper.paper_id}")
    console.print(f"  Sections: {len(paper.sections)}")
    console.print(f"  Citations: {len(paper.citations)}")


@app.command()
def ingest_dir(directory: str = typer.Argument(..., help="Directory containing PDFs")):
    """Batch ingest all PDFs in a directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        console.print(f"[red]Not a directory: {directory}[/red]")
        raise typer.Exit(1)

    db = _get_db()
    pdfs = list(dir_path.glob("*.pdf"))
    console.print(f"Found {len(pdfs)} PDF files.")

    for pdf in pdfs:
        try:
            paper = extract_pdf(str(pdf))
            paper = segment_sections(paper)
            paper.citations = extract_citations(paper.raw_text)
            db.save_paper(paper)
            console.print(f"  [green]+[/green] {paper.title} ({paper.paper_id})")
        except Exception as e:
            console.print(f"  [red]x[/red] {pdf.name}: {e}")

    console.print(f"[green]Done.[/green]")


@app.command(name="decompose")
def decompose_cmd(
    paper_id: str = typer.Option(None, help="Specific paper ID to decompose"),
    all_papers: bool = typer.Option(False, "--all", help="Decompose all papers"),
    llm: bool = typer.Option(False, "--llm", help="Use NVIDIA NIM LLM for decomposition"),
):
    """Extract atomic units from ingested papers."""
    db = _get_db()

    if paper_id:
        paper_ids = [paper_id]
    elif all_papers:
        with db.connect() as conn:
            rows = conn.execute("SELECT paper_id FROM papers").fetchall()
            paper_ids = [r["paper_id"] for r in rows]
    else:
        console.print("[yellow]Specify --paper-id or --all[/yellow]")
        raise typer.Exit(1)

    if llm:
        from resmem.decomposition.llm_decomposer import decompose_with_llm
        decompose_fn = decompose_with_llm
        console.print("[cyan]Using NVIDIA NIM LLM for decomposition.[/cyan]")
    else:
        decompose_fn = decompose

    from resmem.models.paper import Paper, Section

    total_units = 0
    for pid in paper_ids:
        data = db.get_paper(pid)
        if not data:
            console.print(f"  [red]Paper not found: {pid}[/red]")
            continue

        paper = Paper(
            paper_id=data["paper"]["paper_id"],
            title=data["paper"]["title"],
            authors=json.loads(data["paper"]["authors"]),
            year=data["paper"]["year"],
            source_path=data["paper"]["source_path"],
            ingested_at=data["paper"]["ingested_at"],
            raw_text=data["paper"].get("raw_text", ""),
            sections=[
                Section(
                    section_id=s["section_id"],
                    heading=s["heading"],
                    text=s["text"],
                    start_page=s["start_page"],
                    end_page=s["end_page"],
                )
                for s in data["sections"]
            ],
        )

        units = decompose_fn(paper)
        for unit in units:
            db.save_unit(unit)

        console.print(f"  [green]+[/green] {paper.title}: {len(units)} units extracted")
        total_units += len(units)

    console.print(f"[green]Total units extracted: {total_units}[/green]")


@app.command(name="canonicalize")
def canonicalize_cmd(
    unit_id: str = typer.Option(None, help="Specific unit ID"),
    pending: bool = typer.Option(False, "--pending", help="Process all uncanonicalized units"),
):
    """Run canonicalization on atomic units."""
    db, retriever, graph, page_index, canonicalizer, _ = _get_full_stack()
    canonicalizer.load_index()

    if unit_id:
        unit_data = None
        with db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM atomic_units WHERE unit_id = ?", (unit_id,)
            ).fetchone()
            if row:
                unit_data = dict(row)
        if not unit_data:
            console.print(f"[red]Unit not found: {unit_id}[/red]")
            raise typer.Exit(1)
        units_data = [unit_data]
    elif pending:
        units_data = db.get_uncanonicalized_units()
    else:
        console.print("[yellow]Specify --unit-id or --pending[/yellow]")
        raise typer.Exit(1)

    from resmem.models.unit import AtomicUnit, Provenance

    for ud in units_data:
        provenance = Provenance.model_validate_json(ud["provenance"])
        embedding = db.unpack_embedding(ud["embedding"]) if ud["embedding"] else None
        unit = AtomicUnit(
            unit_id=ud["unit_id"],
            unit_type=UnitType(ud["unit_type"]),
            content=ud["content"],
            provenance=provenance,
            embedding=embedding,
            created_at=ud["created_at"],
            validated=bool(ud["validated"]),
            canonical_node_id=ud["canonical_node_id"],
        )

        result = canonicalizer.canonicalize_unit(unit)

        if result.needs_review:
            console.print(
                f"  [yellow]?[/yellow] {unit.content[:80]}... -> NEEDS REVIEW "
                f"(sim={result.similarity:.3f})"
            )
        elif result.decision == EquivalenceDecision.MERGE:
            console.print(
                f"  [blue]M[/blue] {unit.content[:80]}... -> merged into {result.target_node_id}"
            )
        else:
            console.print(
                f"  [green]+[/green] {unit.content[:80]}... -> new node created"
            )

        # Update index for affected nodes
        if unit.canonical_node_id:
            node_data = db.get_canonical_node(unit.canonical_node_id)
            if node_data:
                graph.add_node(
                    __import__("resmem.models.graph", fromlist=["CanonicalNode"]).CanonicalNode(
                        node_id=node_data["node_id"],
                        unit_type=node_data["unit_type"],
                        canonical_content=node_data["canonical_content"],
                        source_unit_ids=json.loads(node_data["source_unit_ids"]),
                        embedding=db.unpack_embedding(node_data["embedding"]),
                        paper_ids=json.loads(node_data["paper_ids"]),
                        created_at=node_data["created_at"],
                        updated_at=node_data["updated_at"],
                    )
                )
                page_index.index_node(
                    node_data["node_id"],
                    node_data["unit_type"],
                    node_data["canonical_content"],
                )

    # Handle pending reviews
    reviews = canonicalizer.get_pending_reviews()
    if reviews:
        console.print(f"\n[yellow]{len(reviews)} units pending human review.[/yellow]")
        console.print("Run 'resmem review' to resolve them.")

    canonicalizer.save_index()
    console.print("[green]Canonicalization complete.[/green]")


@app.command()
def review():
    """Interactive review of pending canonicalization decisions."""
    db, retriever, graph, page_index, canonicalizer, _ = _get_full_stack()
    canonicalizer.load_index()

    # Re-run canonicalization to find pending reviews
    units_data = db.get_uncanonicalized_units()
    if not units_data:
        console.print("[green]No units pending review.[/green]")
        return

    from resmem.models.unit import AtomicUnit, Provenance

    for ud in units_data:
        provenance = Provenance.model_validate_json(ud["provenance"])
        embedding = db.unpack_embedding(ud["embedding"]) if ud["embedding"] else None
        unit = AtomicUnit(
            unit_id=ud["unit_id"],
            unit_type=UnitType(ud["unit_type"]),
            content=ud["content"],
            provenance=provenance,
            embedding=embedding,
            created_at=ud["created_at"],
            validated=bool(ud["validated"]),
        )

        result = canonicalizer.canonicalize_unit(unit)
        if not result.needs_review:
            continue

        # Show review interface
        console.print(Panel(
            f"[bold]New Unit:[/bold]\n{unit.content[:300]}\n\n"
            f"[bold]Best Match (sim={result.similarity:.3f}):[/bold]",
            title=f"Review: {unit.unit_type.value}",
        ))

        if result.target_node_id:
            node_data = db.get_canonical_node(result.target_node_id)
            if node_data:
                console.print(f"  Existing: {node_data['canonical_content'][:300]}")

        choice = typer.prompt("Action [m]erge / [l]ink / [c]reate new", default="c")
        if choice.lower().startswith("m") and result.target_node_id:
            canonicalizer.resolve_review(unit, EquivalenceDecision.MERGE, result.target_node_id)
            console.print("[blue]Merged.[/blue]")
        elif choice.lower().startswith("l") and result.target_node_id:
            canonicalizer.resolve_review(unit, EquivalenceDecision.LINK, result.target_node_id)
            console.print("[cyan]Linked.[/cyan]")
        else:
            canonicalizer.resolve_review(unit, EquivalenceDecision.CREATE)
            console.print("[green]Created new node.[/green]")

    canonicalizer.save_index()


@app.command(name="query")
def query_cmd(
    question: str = typer.Argument(..., help="Natural language query"),
    unit_type: str = typer.Option(None, "--type", "-t", help="Filter by unit type"),
    top_k: int = typer.Option(10, "--top-k", "-k", help="Number of results"),
):
    """Query the research memory."""
    db, retriever, graph, page_index, canonicalizer, pipeline = _get_full_stack()

    results = pipeline.query(question, unit_type=unit_type, top_k=top_k)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title=f"Results for: {question}")
    table.add_column("#", style="dim", width=3)
    table.add_column("Type", width=12)
    table.add_column("Content", width=60)
    table.add_column("Score", width=8)
    table.add_column("Papers", width=8)

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            r.unit_type,
            r.canonical_content[:100] + ("..." if len(r.canonical_content) > 100 else ""),
            f"{r.score:.3f}",
            str(len(r.paper_ids)),
        )

    console.print(table)

    # Show connections for top result
    if results and results[0].connected_nodes:
        console.print(f"\n[bold]Connections for top result ({results[0].node_id}):[/bold]")
        for cn in results[0].connected_nodes:
            console.print(
                f"  {cn.get('edge_type', '?')} -> {cn.get('canonical_content', '?')[:60]}"
            )


@app.command()
def pipeline(
    pdf_path: str = typer.Argument(..., help="Path to PDF file"),
    auto: bool = typer.Option(True, help="Auto-resolve canonicalization (no review)"),
    llm: bool = typer.Option(False, "--llm", help="Use NVIDIA NIM LLM for decomposition"),
):
    """Full pipeline: ingest -> decompose -> canonicalize a single PDF."""
    path = Path(pdf_path)
    if not path.exists():
        console.print(f"[red]File not found: {pdf_path}[/red]")
        raise typer.Exit(1)

    db, retriever, graph, page_index, canonicalizer, _ = _get_full_stack()
    canonicalizer.load_index()

    if llm:
        from resmem.decomposition.llm_decomposer import decompose_with_llm
        decompose_fn = decompose_with_llm
        console.print("[cyan]Using NVIDIA NIM LLM for decomposition.[/cyan]")
    else:
        decompose_fn = decompose

    # Ingest
    console.print(f"[bold]Ingesting:[/bold] {path.name}")
    paper = extract_pdf(str(path))
    paper = segment_sections(paper)
    paper.citations = extract_citations(paper.raw_text)
    db.save_paper(paper)
    console.print(f"  Title: {paper.title} | Sections: {len(paper.sections)}")

    # Decompose
    units = decompose_fn(paper)
    for unit in units:
        db.save_unit(unit)
    console.print(f"  Units extracted: {len(units)}")

    # Canonicalize
    from resmem.models.graph import CanonicalNode

    for unit in units:
        result = canonicalizer.canonicalize_unit(unit)
        status = result.decision.value
        if result.needs_review and auto:
            # Auto-resolve: create new node for safety
            canonicalizer.resolve_review(unit, EquivalenceDecision.CREATE)
            status = "created (auto)"
        console.print(f"  [{unit.unit_type.value}] {status}")

        # Update graph and index
        if unit.canonical_node_id:
            node_data = db.get_canonical_node(unit.canonical_node_id)
            if node_data:
                node = CanonicalNode(
                    node_id=node_data["node_id"],
                    unit_type=node_data["unit_type"],
                    canonical_content=node_data["canonical_content"],
                    source_unit_ids=json.loads(node_data["source_unit_ids"]),
                    embedding=db.unpack_embedding(node_data["embedding"]),
                    paper_ids=json.loads(node_data["paper_ids"]),
                    created_at=node_data["created_at"],
                    updated_at=node_data["updated_at"],
                )
                graph.add_node(node)
                page_index.index_node(
                    node_data["node_id"],
                    node_data["unit_type"],
                    node_data["canonical_content"],
                )

    # Create intra-paper edges
    paper_nodes = []
    for unit in units:
        if unit.canonical_node_id:
            paper_nodes.append((unit.unit_type, unit.canonical_node_id))

    method_nodes = [nid for ut, nid in paper_nodes if ut == UnitType.CORE_METHOD]
    eval_nodes = [nid for ut, nid in paper_nodes if ut == UnitType.EVALUATION_STRATEGY]
    claim_nodes = [nid for ut, nid in paper_nodes if ut == UnitType.MAIN_CLAIM]

    for m in method_nodes:
        for e in eval_nodes:
            edge = Edge(
                edge_id=uuid.uuid4().hex[:16],
                source_node_id=m,
                target_node_id=e,
                edge_type=EdgeType.EVALUATES,
                paper_id=paper.paper_id,
            )
            db.save_edge(edge)
            graph.add_edge(edge)
        for c in claim_nodes:
            edge = Edge(
                edge_id=uuid.uuid4().hex[:16],
                source_node_id=m,
                target_node_id=c,
                edge_type=EdgeType.SUPPORTS,
                paper_id=paper.paper_id,
            )
            db.save_edge(edge)
            graph.add_edge(edge)

    for e in eval_nodes:
        for c in claim_nodes:
            edge = Edge(
                edge_id=uuid.uuid4().hex[:16],
                source_node_id=e,
                target_node_id=c,
                edge_type=EdgeType.SUPPORTS,
                paper_id=paper.paper_id,
            )
            db.save_edge(edge)
            graph.add_edge(edge)

    # Reindex neighborhoods
    for _, nid in paper_nodes:
        page_index.reindex_neighborhood(nid)

    canonicalizer.save_index()
    console.print(f"[green]Pipeline complete for: {paper.title}[/green]")


@app.command(name="pipeline-dir")
def pipeline_dir(
    directory: str = typer.Argument(..., help="Directory containing PDFs"),
    auto: bool = typer.Option(True, help="Auto-resolve canonicalization"),
    llm: bool = typer.Option(False, "--llm", help="Use NVIDIA NIM LLM for decomposition"),
):
    """Full pipeline for all PDFs in a directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        console.print(f"[red]Not a directory: {directory}[/red]")
        raise typer.Exit(1)

    pdfs = sorted(dir_path.glob("*.pdf"))
    console.print(f"Found {len(pdfs)} PDF files.\n")

    for i, pdf in enumerate(pdfs, 1):
        console.print(f"[bold]--- [{i}/{len(pdfs)}] ---[/bold]")
        try:
            pipeline(str(pdf), auto=auto, llm=llm)
        except Exception as e:
            console.print(f"[red]Error processing {pdf.name}: {e}[/red]")
        console.print()


@app.command()
def stats():
    """Show system statistics."""
    db = _get_db()
    s = db.get_stats()

    table = Table(title="Research Memory Stats")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Papers ingested", str(s["papers"]))
    table.add_row("Atomic units", str(s["atomic_units"]))
    table.add_row("Canonical nodes", str(s["canonical_nodes"]))
    table.add_row("Graph edges", str(s["edges"]))
    table.add_row(
        "Compression ratio",
        f"{s['compression_ratio']:.3f}" if s["atomic_units"] > 0 else "N/A",
    )
    table.add_row(
        "Sub-linear growth",
        "[green]Yes[/green]" if s["compression_ratio"] < 0.9 else "[yellow]Not yet[/yellow]"
        if s["atomic_units"] > 5 else "N/A",
    )

    console.print(table)


@app.command(name="graph-stats")
def graph_stats():
    """Show graph topology statistics."""
    db = _get_db()
    graph = MemoryGraph(db)
    graph.load_from_db(db)

    console.print(f"Nodes: {graph.node_count()}")
    console.print(f"Edges: {graph.edge_count()}")

    if graph.node_count() > 0:
        centrality = graph.degree_centrality()
        if centrality:
            top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:10]
            console.print("\n[bold]Top nodes by centrality:[/bold]")
            for nid, score in top:
                data = graph.get_node_data(nid)
                content = data.get("canonical_content", "?")[:60] if data else "?"
                console.print(f"  {score:.3f}  {nid[:8]}  {content}")


@app.command()
def neighbors(
    node_id: str = typer.Argument(..., help="Node ID"),
    depth: int = typer.Option(1, "--depth", "-d", help="Expansion depth"),
):
    """Show neighbors of a canonical node."""
    db = _get_db()
    graph = MemoryGraph(db)
    graph.load_from_db(db)

    node_data = graph.get_node_data(node_id)
    if not node_data:
        console.print(f"[red]Node not found: {node_id}[/red]")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold]{node_data.get('unit_type', '?')}:[/bold] "
        f"{node_data.get('canonical_content', '?')[:200]}",
        title=f"Node {node_id}",
    ))

    nbrs = graph.get_neighbors(node_id, depth=depth)
    if not nbrs:
        console.print("[dim]No neighbors.[/dim]")
        return

    table = Table(title="Neighbors")
    table.add_column("Node ID", width=12)
    table.add_column("Edge", width=12)
    table.add_column("Dir", width=4)
    table.add_column("Depth", width=5)
    table.add_column("Content", width=50)

    for n in nbrs:
        table.add_row(
            n["node_id"][:12],
            n.get("edge_type", "?"),
            n.get("direction", "?"),
            str(n.get("depth", "?")),
            n.get("canonical_content", "?")[:50],
        )

    console.print(table)


if __name__ == "__main__":
    app()
