"""Section segmentation using heading detection heuristics."""
import re
import uuid

from resmem.models.paper import Paper, Section

# Common academic paper section headings
HEADING_PATTERNS = [
    r"^(?:(?:\d+\.?\s*)?)(Abstract)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Introduction)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Related\s+Work)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Background)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Preliminaries)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Methods?|Methodology)\s*$",
    r"^(?:(?:\d+\.?\s*)?)((?:Proposed\s+)?(?:Approach|Framework|Model|System|Architecture))\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Experiments?|Experimental\s+(?:Setup|Results?))\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Results?(?:\s+and\s+Discussion)?)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Evaluation)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Discussion)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Analysis)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Ablation\s+Stud(?:y|ies))\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Conclusion|Conclusions|Concluding\s+Remarks)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Future\s+Work)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Limitations?)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(References|Bibliography)\s*$",
    r"^(?:(?:\d+\.?\s*)?)(Appendi(?:x|ces))\s*$",
    # Numbered headings like "3. Method" or "3 Method"
    r"^(\d+\.?\s+[A-Z][a-zA-Z\s]+)\s*$",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in HEADING_PATTERNS]


def _find_headings(text: str) -> list[tuple[int, str]]:
    """Find section heading positions and names in text."""
    headings = []
    for line_start in range(len(text)):
        if line_start > 0 and text[line_start - 1] != "\n":
            continue
        line_end = text.find("\n", line_start)
        if line_end == -1:
            line_end = len(text)
        line = text[line_start:line_end].strip()
        if not line or len(line) > 80:
            continue
        for pattern in COMPILED_PATTERNS:
            m = pattern.match(line)
            if m:
                heading_name = m.group(1).strip()
                headings.append((line_start, heading_name))
                break
    return headings


def segment_sections(paper: Paper) -> Paper:
    """Segment a paper's raw text into sections.

    Updates paper.sections in place and returns the paper.
    """
    text = paper.raw_text
    if not text.strip():
        return paper

    headings = _find_headings(text)

    if not headings:
        # Fallback: treat entire text as one section
        section = Section(
            section_id=f"{paper.paper_id}_s0",
            heading="Full Text",
            text=text.strip(),
        )
        paper.sections = [section]
        return paper

    sections = []
    for i, (pos, heading) in enumerate(headings):
        # Section text runs from after this heading line to the next heading
        line_end = text.find("\n", pos)
        if line_end == -1:
            line_end = len(text)
        start = line_end + 1

        if i + 1 < len(headings):
            end = headings[i + 1][0]
        else:
            end = len(text)

        section_text = text[start:end].strip()
        if section_text:
            section = Section(
                section_id=f"{paper.paper_id}_s{i}",
                heading=heading,
                text=section_text,
            )
            sections.append(section)

    # If there's text before the first heading, capture it
    if headings and headings[0][0] > 0:
        preamble = text[: headings[0][0]].strip()
        if preamble:
            pre_section = Section(
                section_id=f"{paper.paper_id}_pre",
                heading="Preamble",
                text=preamble,
            )
            sections.insert(0, pre_section)

    paper.sections = sections
    return paper
