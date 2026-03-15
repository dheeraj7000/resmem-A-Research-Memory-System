"""Citation extraction from paper text."""
import re

from resmem.models.paper import Citation

# Patterns for inline citations
BRACKET_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
AUTHOR_YEAR_CITE = re.compile(r"\(([A-Z][a-z]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-z]+))?(?:,\s*\d{4}))\)")


def extract_citations(text: str) -> list[Citation]:
    """Extract citation references from paper text.

    MVP: extracts bracketed numeric references and (Author, Year) patterns.
    """
    citations = []
    seen = set()

    for match in BRACKET_CITE.finditer(text):
        raw = match.group(0)
        if raw not in seen:
            seen.add(raw)
            # Get surrounding context
            start = max(0, match.start() - 50)
            end = min(len(text), match.end() + 50)
            context = text[start:end].strip()
            citations.append(Citation(
                raw_text=raw,
                position_in_text=context,
            ))

    for match in AUTHOR_YEAR_CITE.finditer(text):
        raw = match.group(0)
        if raw not in seen:
            seen.add(raw)
            start = max(0, match.start() - 50)
            end = min(len(text), match.end() + 50)
            context = text[start:end].strip()
            citations.append(Citation(
                raw_text=raw,
                resolved_title=match.group(1),
                position_in_text=context,
            ))

    return citations
