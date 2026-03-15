"""Dynamic PageIndex combining FTS5, structural tags, and graph neighborhoods."""
import re
from collections import Counter

from resmem.graph.memory_graph import MemoryGraph
from resmem.models.unit import UnitType
from resmem.storage.database import Database

# UnitType to structural tag mapping
UNIT_TYPE_TAGS = {
    UnitType.CORE_METHOD.value: ["method"],
    UnitType.EVALUATION_STRATEGY.value: ["evaluation"],
    UnitType.MAIN_CLAIM.value: ["claim"],
}

# Domain keyword lists (extensible)
DOMAIN_KEYWORDS = {
    "nlp": ["language", "text", "nlp", "token", "word", "sentence", "parsing",
             "translation", "sentiment", "ner", "generation", "lm"],
    "cv": ["image", "vision", "visual", "pixel", "detection", "segmentation",
            "recognition", "cnn", "convolution"],
    "ml": ["learning", "training", "model", "neural", "network", "deep",
            "classification", "regression", "loss", "optimization"],
    "transformer": ["transformer", "attention", "self-attention", "multi-head",
                     "positional", "encoder", "decoder"],
    "reinforcement": ["reward", "policy", "agent", "environment", "rl",
                       "reinforcement", "mdp", "episode"],
    "graph": ["graph", "node", "edge", "gnn", "message passing", "adjacency"],
    "generative": ["generative", "gan", "vae", "diffusion", "generation",
                     "synthesis", "sampling"],
}


def extract_domain_tags(text: str) -> list[str]:
    """Extract domain tags from text using keyword matching."""
    text_lower = text.lower()
    tags = []
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits >= 2:
            tags.append(domain)
    return tags


def extract_terms(text: str) -> list[str]:
    """Extract indexable terms from text."""
    # Simple tokenization + stopword removal
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "and", "but", "or",
        "not", "no", "nor", "so", "yet", "both", "either", "neither", "each",
        "every", "all", "any", "few", "more", "most", "other", "some", "such",
        "than", "too", "very", "just", "also", "only", "own", "same", "that",
        "this", "these", "those", "it", "its", "we", "our", "they", "their",
        "which", "what", "who", "whom", "how", "when", "where", "why",
    }
    words = re.findall(r"\b[a-z][a-z0-9]+\b", text.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


class PageIndex:
    """Dynamic PageIndex for structured retrieval."""

    def __init__(self, db: Database, graph: MemoryGraph):
        self.db = db
        self.graph = graph

    def index_node(self, node_id: str, unit_type: str, content: str) -> None:
        """Create or update index entry for a canonical node."""
        structural_tags = UNIT_TYPE_TAGS.get(unit_type, [])
        domain_tags = extract_domain_tags(content)
        neighborhood = self.graph.get_neighborhood_ids(node_id, depth=1)

        self.db.upsert_index_entry(
            node_id=node_id,
            content=content,
            structural_tags=structural_tags,
            domain_tags=domain_tags,
            graph_neighborhood=neighborhood,
        )

    def reindex_neighborhood(self, node_id: str) -> None:
        """Recompute index entries for a node and its neighbors."""
        neighbors = self.graph.get_neighborhood_ids(node_id, depth=1)
        all_nodes = [node_id] + neighbors

        for nid in all_nodes:
            node_data = self.db.get_canonical_node(nid)
            if node_data:
                self.index_node(
                    nid,
                    node_data["unit_type"],
                    node_data["canonical_content"],
                )

    def search(
        self,
        query: str,
        unit_type: str | None = None,
        domain: str | None = None,
        limit: int = 20,
    ) -> list[dict]:
        """Search the index with optional structural/domain filters.

        Returns list of dicts with node_id and rank.
        """
        # Build FTS5 query
        parts = []
        terms = extract_terms(query)
        if terms:
            parts.append(" OR ".join(terms))

        if unit_type:
            tags = UNIT_TYPE_TAGS.get(unit_type, [unit_type])
            parts.append(f"structural_tags:({' OR '.join(tags)})")

        if domain:
            parts.append(f"domain_tags:({domain})")

        if not parts:
            return []

        fts_query = " AND ".join(f"({p})" for p in parts) if len(parts) > 1 else parts[0]

        try:
            results = self.db.search_index(fts_query, limit=limit)
            return results
        except Exception:
            # Fallback to simpler query if FTS5 syntax fails
            if terms:
                simple_query = " OR ".join(terms)
                return self.db.search_index(simple_query, limit=limit)
            return []

    def rebuild_all(self) -> int:
        """Rebuild the entire index from scratch. Returns count of indexed nodes."""
        nodes = self.db.get_all_canonical_nodes()
        for node_data in nodes:
            self.index_node(
                node_data["node_id"],
                node_data["unit_type"],
                node_data["canonical_content"],
            )
        return len(nodes)
