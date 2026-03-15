"""Dynamic PageIndex models."""
from enum import Enum

from pydantic import BaseModel, Field


class StructuralTag(str, Enum):
    """Structural role tags for index entries."""
    METHOD = "method"
    CLAIM = "claim"
    EVALUATION = "evaluation"
    BASELINE = "baseline"
    DATASET = "dataset"
    METRIC = "metric"


class IndexEntry(BaseModel):
    """An entry in the Dynamic PageIndex."""
    entry_id: str
    node_id: str
    terms: list[str] = Field(default_factory=list)
    structural_tags: list[str] = Field(default_factory=list)
    domain_tags: list[str] = Field(default_factory=list)
    graph_neighborhood: list[str] = Field(default_factory=list)
