"""Decompose papers into atomic research units using heuristics."""
import re
import uuid
from datetime import datetime

from resmem.models.paper import Paper
from resmem.models.unit import AtomicUnit, Provenance, UnitType

# Section heading keywords mapped to unit types
METHOD_HEADINGS = {"method", "methodology", "approach", "framework", "model",
                   "system", "architecture", "proposed", "algorithm"}
EVAL_HEADINGS = {"experiment", "experimental", "evaluation", "results",
                 "ablation", "analysis", "benchmark", "baseline"}
CLAIM_HEADINGS = {"abstract", "introduction", "conclusion", "contribution",
                  "summary", "concluding"}


def _heading_matches(heading: str, keywords: set[str]) -> bool:
    """Check if a section heading matches any keyword set."""
    heading_lower = heading.lower()
    return any(kw in heading_lower for kw in keywords)


def _extract_key_sentences(text: str, max_sentences: int = 5) -> str:
    """Extract the most informative sentences from a section.

    Uses positional heuristics: first sentences are usually the most important.
    """
    # Split into sentences (simple heuristic)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        return text[:500].strip()

    # Take lead sentences (most informative in academic writing)
    selected = sentences[:max_sentences]
    return " ".join(selected)


def _extract_claim(text: str) -> str:
    """Extract the main claim from abstract/intro/conclusion text."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    # Look for claim signals
    claim_signals = [
        r"\bwe (?:propose|present|introduce|show|demonstrate|prove)\b",
        r"\bour (?:approach|method|model|system|contribution)\b",
        r"\bthis (?:paper|work|study)\b",
        r"\bthe main (?:contribution|result|finding)\b",
        r"\bstate-of-the-art\b",
        r"\boutperform\b",
        r"\bachiev(?:e|es|ed|ing)\b",
    ]

    # Score sentences by claim signals
    scored = []
    for s in sentences:
        score = sum(1 for p in claim_signals if re.search(p, s, re.IGNORECASE))
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Take top scoring sentences, up to 3
    top = [s for _, s in scored[:3] if _]
    if not top:
        top = sentences[:3]

    return " ".join(top)


def decompose(paper: Paper) -> list[AtomicUnit]:
    """Decompose a paper into atomic research units.

    MVP: extracts one unit each for Core Method, Evaluation Strategy, Main Claim.
    """
    units = []

    # Classify sections by type
    method_text = []
    eval_text = []
    claim_text = []

    for section in paper.sections:
        if _heading_matches(section.heading, METHOD_HEADINGS):
            method_text.append(section)
        elif _heading_matches(section.heading, EVAL_HEADINGS):
            eval_text.append(section)
        elif _heading_matches(section.heading, CLAIM_HEADINGS):
            claim_text.append(section)

    # Fallback: if no sections matched, use full text heuristics
    if not method_text and not eval_text and not claim_text:
        if paper.sections:
            # Use first section for claim, middle for method, last for eval
            n = len(paper.sections)
            claim_text = [paper.sections[0]]
            if n > 1:
                method_text = [paper.sections[n // 2]]
            if n > 2:
                eval_text = [paper.sections[-1]]

    # Extract Core Method
    if method_text:
        combined = " ".join(s.text for s in method_text)
        content = _extract_key_sentences(combined)
        source_section = method_text[0]
        units.append(AtomicUnit(
            unit_id=uuid.uuid4().hex[:16],
            unit_type=UnitType.CORE_METHOD,
            content=content,
            provenance=Provenance(
                paper_id=paper.paper_id,
                section_id=source_section.section_id,
                source_text=content[:500],
                page_number=source_section.start_page,
            ),
            created_at=datetime.now(),
        ))

    # Extract Evaluation Strategy
    if eval_text:
        combined = " ".join(s.text for s in eval_text)
        content = _extract_key_sentences(combined)
        source_section = eval_text[0]
        units.append(AtomicUnit(
            unit_id=uuid.uuid4().hex[:16],
            unit_type=UnitType.EVALUATION_STRATEGY,
            content=content,
            provenance=Provenance(
                paper_id=paper.paper_id,
                section_id=source_section.section_id,
                source_text=content[:500],
                page_number=source_section.start_page,
            ),
            created_at=datetime.now(),
        ))

    # Extract Main Claim
    if claim_text:
        combined = " ".join(s.text for s in claim_text)
        content = _extract_claim(combined)
        source_section = claim_text[0]
        units.append(AtomicUnit(
            unit_id=uuid.uuid4().hex[:16],
            unit_type=UnitType.MAIN_CLAIM,
            content=content,
            provenance=Provenance(
                paper_id=paper.paper_id,
                section_id=source_section.section_id,
                source_text=content[:500],
                page_number=source_section.start_page,
            ),
            created_at=datetime.now(),
        ))

    return units
