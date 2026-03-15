"""LLM-powered decomposition using NVIDIA NIM for higher-quality extraction."""
import json
import uuid
from datetime import datetime

from resmem.llm.nim_client import chat
from resmem.models.paper import Paper
from resmem.models.unit import AtomicUnit, Provenance, UnitType

SYSTEM_PROMPT = """\
You are a research paper analysis assistant. Your job is to extract structured \
atomic knowledge units from academic papers.

For each paper, extract the following unit types:
1. **core_method** - The main technical approach, algorithm, or architecture proposed.
2. **evaluation_strategy** - How the method was evaluated (datasets, metrics, baselines, experimental setup).
3. **main_claim** - The central thesis or key findings/contributions of the paper.

Rules:
- Each unit must be self-contained and understandable without the original paper.
- Be specific and precise. Include key details (model names, dataset names, metric values).
- For core_method: describe WHAT the method does and HOW it works.
- For evaluation_strategy: describe WHAT was measured, on WHICH benchmarks, against WHICH baselines.
- For main_claim: state the claim concisely with supporting evidence or numbers if available.
- You may extract multiple units per type if the paper has distinct methods or claims.

Respond with a JSON array of objects. Each object must have:
- "unit_type": one of "core_method", "evaluation_strategy", "main_claim"
- "content": the extracted text (2-5 sentences)
- "section_hint": which section of the paper this was extracted from (e.g. "Abstract", "Methods", "Results")

Example response:
[
  {"unit_type": "core_method", "content": "The paper proposes ...", "section_hint": "Methods"},
  {"unit_type": "evaluation_strategy", "content": "The method is evaluated ...", "section_hint": "Experiments"},
  {"unit_type": "main_claim", "content": "The authors demonstrate ...", "section_hint": "Abstract"}
]

Respond ONLY with the JSON array. No markdown, no explanation.\
"""


def _build_paper_prompt(paper: Paper) -> str:
    """Build a user prompt from a Paper, respecting token limits."""
    parts = [f"Title: {paper.title}"]
    if paper.authors:
        parts.append(f"Authors: {', '.join(paper.authors)}")
    if paper.year:
        parts.append(f"Year: {paper.year}")
    parts.append("")

    if paper.sections:
        for section in paper.sections:
            header = f"## {section.heading}"
            # Truncate very long sections to stay within token limits
            text = section.text[:3000]
            if len(section.text) > 3000:
                text += " [truncated]"
            parts.append(f"{header}\n{text}\n")
    else:
        # Fallback to raw text
        text = paper.raw_text[:10000]
        if len(paper.raw_text) > 10000:
            text += "\n[truncated]"
        parts.append(text)

    return "\n".join(parts)


def _find_section(paper: Paper, hint: str) -> tuple[str, int]:
    """Find the best matching section ID and page number for a section hint."""
    if not paper.sections:
        return ("unknown", 0)

    hint_lower = hint.lower()
    for section in paper.sections:
        if hint_lower in section.heading.lower() or section.heading.lower() in hint_lower:
            return (section.section_id, section.start_page)

    # Fallback to first section
    return (paper.sections[0].section_id, paper.sections[0].start_page)


def _parse_response(raw: str) -> list[dict]:
    """Parse the LLM JSON response, handling common formatting issues."""
    text = raw.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    return json.loads(text)


def decompose_with_llm(paper: Paper) -> list[AtomicUnit]:
    """Decompose a paper using NVIDIA NIM LLM for higher-quality extraction."""
    user_prompt = _build_paper_prompt(paper)
    raw_response = chat(SYSTEM_PROMPT, user_prompt)

    try:
        extracted = _parse_response(raw_response)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(
            f"LLM returned invalid JSON: {e}\nResponse: {raw_response[:500]}"
        )

    valid_types = {t.value for t in UnitType}
    units = []

    for item in extracted:
        unit_type_str = item.get("unit_type", "")
        if unit_type_str not in valid_types:
            continue

        content = item.get("content", "").strip()
        if not content:
            continue

        section_hint = item.get("section_hint", "")
        section_id, page_number = _find_section(paper, section_hint)

        units.append(AtomicUnit(
            unit_id=uuid.uuid4().hex[:16],
            unit_type=UnitType(unit_type_str),
            content=content,
            provenance=Provenance(
                paper_id=paper.paper_id,
                section_id=section_id,
                source_text=content[:500],
                page_number=page_number,
            ),
            created_at=datetime.now(),
        ))

    if not units:
        raise ValueError("LLM extraction produced no valid units")

    return units
