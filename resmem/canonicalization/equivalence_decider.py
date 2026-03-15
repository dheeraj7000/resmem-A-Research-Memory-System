"""Equivalence decision logic for canonicalization."""
from dataclasses import dataclass

from resmem.config import settings
from resmem.models.unit import EquivalenceDecision


@dataclass
class CandidateMatch:
    """A potential match from the candidate retriever."""
    node_id: str
    similarity: float
    canonical_content: str = ""


@dataclass
class DecisionResult:
    """Result of an equivalence decision."""
    decision: EquivalenceDecision
    target_node_id: str | None = None  # For MERGE or LINK
    similarity: float = 0.0
    needs_review: bool = False


def decide(
    unit_content: str,
    candidates: list[CandidateMatch],
    auto_merge_threshold: float | None = None,
    review_threshold: float | None = None,
) -> DecisionResult:
    """Decide whether a new unit should merge, link, or create.

    Decision logic:
    - similarity > auto_merge_threshold: auto-MERGE
    - review_threshold < similarity <= auto_merge_threshold: needs human review
    - similarity <= review_threshold: CREATE new node

    Returns a DecisionResult.
    """
    merge_thresh = auto_merge_threshold or settings.auto_merge_threshold
    review_thresh = review_threshold or settings.review_threshold

    if not candidates:
        return DecisionResult(decision=EquivalenceDecision.CREATE)

    # Best candidate
    best = max(candidates, key=lambda c: c.similarity)

    if best.similarity > merge_thresh:
        return DecisionResult(
            decision=EquivalenceDecision.MERGE,
            target_node_id=best.node_id,
            similarity=best.similarity,
        )
    elif best.similarity > review_thresh:
        return DecisionResult(
            decision=EquivalenceDecision.MERGE,  # Suggested, but needs review
            target_node_id=best.node_id,
            similarity=best.similarity,
            needs_review=True,
        )
    else:
        return DecisionResult(decision=EquivalenceDecision.CREATE)
