"""Atomic research unit models."""
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class UnitType(str, Enum):
    """Types of atomic research units (MVP subset)."""
    CORE_METHOD = "core_method"
    EVALUATION_STRATEGY = "evaluation_strategy"
    MAIN_CLAIM = "main_claim"


class EquivalenceDecision(str, Enum):
    """Decision outcome from canonicalization."""
    MERGE = "merge"
    LINK = "link"
    CREATE = "create"


class Provenance(BaseModel):
    """Tracks where an atomic unit was extracted from."""
    paper_id: str
    section_id: str
    source_text: str
    page_number: int = 0


class AtomicUnit(BaseModel):
    """An atomic, self-contained research unit extracted from a paper."""
    unit_id: str
    unit_type: UnitType
    content: str
    provenance: Provenance
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=datetime.now)
    validated: bool = False
    canonical_node_id: str | None = None
