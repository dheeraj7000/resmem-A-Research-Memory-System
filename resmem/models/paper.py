"""Paper, Section, and Citation models."""
from datetime import datetime
from pydantic import BaseModel, Field


class Section(BaseModel):
    """A section extracted from a paper."""
    section_id: str
    heading: str
    text: str
    start_page: int = 0
    end_page: int = 0


class Citation(BaseModel):
    """A citation reference found in a paper."""
    raw_text: str
    resolved_title: str | None = None
    position_in_text: str = ""


class Paper(BaseModel):
    """A research paper with extracted structure."""
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    source_path: str = ""
    ingested_at: datetime = Field(default_factory=datetime.now)
    sections: list[Section] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    raw_text: str = ""
