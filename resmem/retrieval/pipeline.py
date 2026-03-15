"""End-to-end retrieval pipeline."""
import json
import re
from dataclasses import dataclass, field

import numpy as np

from resmem.canonicalization.candidate_retriever import CandidateRetriever
from resmem.canonicalization.embedder import embed_text
from resmem.config import settings
from resmem.graph.memory_graph import MemoryGraph
from resmem.index.page_index import PageIndex, extract_terms
from resmem.models.unit import UnitType
from resmem.storage.database import Database


@dataclass
class ParsedQuery:
    """A decomposed user query."""
    raw_query: str
    keywords: list[str] = field(default_factory=list)
    unit_type: str | None = None
    domain: str | None = None


@dataclass
class RetrievalResult:
    """A single retrieval result."""
    node_id: str
    canonical_content: str
    unit_type: str
    score: float
    paper_ids: list[str] = field(default_factory=list)
    connected_nodes: list[dict] = field(default_factory=list)


# Query parsing helpers

TYPE_SIGNALS = {
    UnitType.CORE_METHOD.value: [
        r"\bmethod\b", r"\btechnique\b", r"\balgorithm\b", r"\bapproach\b",
        r"\barchitecture\b", r"\bmodel\b", r"\bframework\b",
    ],
    UnitType.EVALUATION_STRATEGY.value: [
        r"\bevaluat\w*\b", r"\bbenchmark\b", r"\bmetric\b", r"\bbaseline\b",
        r"\bablation\b", r"\bexperiment\b", r"\bperformance\b",
    ],
    UnitType.MAIN_CLAIM.value: [
        r"\bclaim\b", r"\bcontribution\b", r"\bfinding\b", r"\bresult\b",
        r"\bshow\b", r"\bdemonstrate\b", r"\bprove\b",
    ],
}


def parse_query(query: str, explicit_type: str | None = None) -> ParsedQuery:
    """Decompose a natural language query into structured sub-queries."""
    keywords = extract_terms(query)

    # Detect unit type from query signals
    unit_type = explicit_type
    if not unit_type:
        best_score = 0
        for utype, patterns in TYPE_SIGNALS.items():
            score = sum(1 for p in patterns if re.search(p, query, re.IGNORECASE))
            if score > best_score:
                best_score = score
                unit_type = utype
        if best_score == 0:
            unit_type = None

    # Detect domain
    from resmem.index.page_index import DOMAIN_KEYWORDS
    domain = None
    best_domain_score = 0
    query_lower = query.lower()
    for d, kws in DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in query_lower)
        if score > best_domain_score:
            best_domain_score = score
            domain = d
    if best_domain_score < 1:
        domain = None

    return ParsedQuery(
        raw_query=query,
        keywords=keywords,
        unit_type=unit_type,
        domain=domain,
    )


class RetrievalPipeline:
    """Structured retrieval combining index search, embedding similarity, and graph expansion."""

    def __init__(self, db: Database, graph: MemoryGraph,
                 page_index: PageIndex, retriever: CandidateRetriever):
        self.db = db
        self.graph = graph
        self.page_index = page_index
        self.retriever = retriever

    def query(
        self,
        query_text: str,
        unit_type: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Execute the full retrieval pipeline.

        Steps:
        1. Parse query
        2. Structured matching via PageIndex
        3. Embedding similarity via FAISS
        4. Graph expansion
        5. Ranking and deduplication
        """
        k = top_k or settings.retrieval_top_k
        parsed = parse_query(query_text, explicit_type=unit_type)

        # Step 1: Index-based structured matching
        index_results = self.page_index.search(
            query_text,
            unit_type=parsed.unit_type,
            domain=parsed.domain,
            limit=k,
        )
        index_node_ids = {r["node_id"]: abs(r["rank"]) for r in index_results}

        # Step 2: Embedding similarity
        query_emb = embed_text(query_text)
        emb_results = self.retriever.search(query_emb, top_k=k)
        emb_node_ids = {node_id: sim for node_id, sim in emb_results}

        # Step 3: Combine candidates
        all_candidates = set(index_node_ids.keys()) | set(emb_node_ids.keys())

        # Step 4: Graph expansion
        expanded = set()
        for nid in list(all_candidates):
            neighbors = self.graph.get_neighborhood_ids(
                nid, depth=settings.graph_expansion_depth
            )
            expanded.update(neighbors)
        all_candidates.update(expanded)

        # Step 5: Score and rank
        scored_results = []
        centrality = self.graph.degree_centrality()

        for nid in all_candidates:
            node_data = self.db.get_canonical_node(nid)
            if not node_data:
                continue

            # Composite score
            index_score = index_node_ids.get(nid, 0.0)
            emb_score = emb_node_ids.get(nid, 0.0)
            centrality_score = centrality.get(nid, 0.0)

            # Weighted combination
            score = (
                0.4 * emb_score +
                0.4 * min(index_score / 10.0, 1.0) +  # Normalize FTS5 rank
                0.2 * centrality_score
            )

            # Get connected nodes for context
            connected = self.graph.get_neighbors(nid, depth=1)

            scored_results.append(RetrievalResult(
                node_id=nid,
                canonical_content=node_data["canonical_content"],
                unit_type=node_data["unit_type"],
                score=score,
                paper_ids=json.loads(node_data["paper_ids"]),
                connected_nodes=connected[:5],  # Limit connected for display
            ))

        # Sort by score descending, deduplicate
        scored_results.sort(key=lambda r: r.score, reverse=True)
        seen = set()
        deduped = []
        for r in scored_results:
            if r.node_id not in seen:
                seen.add(r.node_id)
                deduped.append(r)
                if len(deduped) >= k:
                    break

        return deduped
