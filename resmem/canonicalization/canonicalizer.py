"""Main canonicalization pipeline: embed, retrieve, decide, execute."""
import json
import uuid
from datetime import datetime

import numpy as np

from resmem.canonicalization.candidate_retriever import CandidateRetriever
from resmem.canonicalization.embedder import compute_mean_embedding, embed_text
from resmem.canonicalization.equivalence_decider import (
    CandidateMatch,
    DecisionResult,
    decide,
)
from resmem.models.graph import CanonicalNode, Edge, EdgeType
from resmem.models.unit import AtomicUnit, EquivalenceDecision
from resmem.storage.database import Database


class Canonicalizer:
    """Orchestrates the canonicalization process."""

    def __init__(self, db: Database, retriever: CandidateRetriever | None = None):
        self.db = db
        self.retriever = retriever or CandidateRetriever()
        self._pending_reviews: list[tuple[AtomicUnit, DecisionResult, list[CandidateMatch]]] = []

    def load_index(self) -> None:
        """Load existing FAISS index and populate from DB if needed."""
        if not self.retriever.load():
            # Rebuild from database
            nodes = self.db.get_all_canonical_nodes()
            for node_data in nodes:
                emb = self.db.unpack_embedding(node_data["embedding"])
                self.retriever.add(node_data["node_id"], emb)

    def canonicalize_unit(self, unit: AtomicUnit) -> DecisionResult:
        """Run canonicalization for a single atomic unit.

        Returns the decision result. If needs_review=True, the decision
        is queued for human review.
        """
        # Step 1: Embed
        if unit.embedding is None:
            unit.embedding = embed_text(unit.content)
            self.db.save_unit(unit)

        # Step 2: Retrieve candidates
        raw_candidates = self.retriever.search(unit.embedding)
        candidates = []
        for node_id, sim in raw_candidates:
            node_data = self.db.get_canonical_node(node_id)
            content = node_data["canonical_content"] if node_data else ""
            candidates.append(CandidateMatch(
                node_id=node_id,
                similarity=sim,
                canonical_content=content,
            ))

        # Step 3: Decide
        result = decide(unit.content, candidates)

        if result.needs_review:
            self._pending_reviews.append((unit, result, candidates))
            return result

        # Step 4: Execute decision
        self._execute_decision(unit, result)
        return result

    def _execute_decision(self, unit: AtomicUnit, result: DecisionResult) -> None:
        """Execute a merge, link, or create decision."""
        if result.decision == EquivalenceDecision.MERGE and result.target_node_id:
            self._merge_into(unit, result.target_node_id)
        elif result.decision == EquivalenceDecision.LINK and result.target_node_id:
            self._link_to(unit, result.target_node_id)
        else:
            self._create_new(unit)

    def _create_new(self, unit: AtomicUnit) -> str:
        """Create a new canonical node from a unit."""
        node_id = uuid.uuid4().hex[:16]
        node = CanonicalNode(
            node_id=node_id,
            unit_type=unit.unit_type.value,
            canonical_content=unit.content,
            source_unit_ids=[unit.unit_id],
            embedding=unit.embedding,
            paper_ids=[unit.provenance.paper_id],
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        self.db.save_canonical_node(node)
        self.retriever.add(node_id, unit.embedding)

        # Update unit's canonical_node_id
        unit.canonical_node_id = node_id
        self.db.save_unit(unit)

        return node_id

    def _merge_into(self, unit: AtomicUnit, target_node_id: str) -> None:
        """Merge a unit into an existing canonical node."""
        node_data = self.db.get_canonical_node(target_node_id)
        if not node_data:
            self._create_new(unit)
            return

        # Update canonical node
        source_ids = json.loads(node_data["source_unit_ids"])
        source_ids.append(unit.unit_id)
        paper_ids = json.loads(node_data["paper_ids"])
        if unit.provenance.paper_id not in paper_ids:
            paper_ids.append(unit.provenance.paper_id)

        # Recompute embedding as mean of all source embeddings
        old_emb = self.db.unpack_embedding(node_data["embedding"])
        new_emb = compute_mean_embedding([old_emb, unit.embedding])

        node = CanonicalNode(
            node_id=target_node_id,
            unit_type=node_data["unit_type"],
            canonical_content=node_data["canonical_content"],
            source_unit_ids=source_ids,
            embedding=new_emb,
            paper_ids=paper_ids,
            created_at=datetime.fromisoformat(node_data["created_at"]),
            updated_at=datetime.now(),
            validation_status=node_data["validation_status"],
        )
        self.db.save_canonical_node(node)

        # Update FAISS index
        self.retriever.remove(target_node_id)
        self.retriever.add(target_node_id, new_emb)

        # Update unit
        unit.canonical_node_id = target_node_id
        self.db.save_unit(unit)

    def _link_to(self, unit: AtomicUnit, target_node_id: str) -> None:
        """Create a new node and link it to an existing one."""
        new_node_id = self._create_new(unit)
        edge = Edge(
            edge_id=uuid.uuid4().hex[:16],
            source_node_id=new_node_id,
            target_node_id=target_node_id,
            edge_type=EdgeType.VARIANT_OF,
            evidence=f"Similarity: linked during canonicalization",
            paper_id=unit.provenance.paper_id,
        )
        self.db.save_edge(edge)

    def get_pending_reviews(self) -> list[tuple[AtomicUnit, DecisionResult, list[CandidateMatch]]]:
        """Get units pending human review."""
        return self._pending_reviews

    def resolve_review(self, unit: AtomicUnit, decision: EquivalenceDecision,
                       target_node_id: str | None = None) -> None:
        """Resolve a pending human review with a decision."""
        result = DecisionResult(
            decision=decision,
            target_node_id=target_node_id,
        )
        self._execute_decision(unit, result)
        # Remove from pending
        self._pending_reviews = [
            (u, d, c) for u, d, c in self._pending_reviews
            if u.unit_id != unit.unit_id
        ]

    def save_index(self) -> None:
        """Persist FAISS index to disk."""
        self.retriever.save()
