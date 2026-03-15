"""Graph memory store models."""
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class EdgeType(str, Enum):
    """Types of relationships between canonical nodes."""
    USES = "uses"
    IMPROVES = "improves"
    CONTRADICTS = "contradicts"
    SUPPORTS = "supports"
    EXTENDS = "extends"
    EVALUATES = "evaluates"
    DERIVED_FROM = "derived_from"
    EQUIVALENT_TO = "equivalent_to"
    VARIANT_OF = "variant_of"
    REQUIRES = "requires"
    INSPIRED_BY = "inspired_by"


class CanonicalNode(BaseModel):
    """A canonical (deduplicated) research concept node."""
    node_id: str
    unit_type: str  # UnitType value
    canonical_content: str
    source_unit_ids: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)
    paper_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    validation_status: str = "pending"


class Edge(BaseModel):
    """A typed, directed relationship between canonical nodes."""
    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_type: EdgeType
    weight: float = 1.0
    evidence: str | None = None
    paper_id: str | None = None
