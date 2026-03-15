"""PDF text and metadata extraction using PyMuPDF."""
import hashlib
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF

from resmem.models.paper import Paper


def extract_pdf(pdf_path: str) -> Paper:
    """Extract text and metadata from a PDF file.

    Returns a Paper with raw_text populated but sections not yet segmented.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(path))

    # Compute content hash as paper_id
    raw_bytes = path.read_bytes()
    paper_id = hashlib.sha256(raw_bytes).hexdigest()[:16]

    # Extract metadata
    meta = doc.metadata or {}
    title = meta.get("title", "").strip() or path.stem
    authors_raw = meta.get("author", "")
    authors = [a.strip() for a in authors_raw.split(",") if a.strip()] if authors_raw else []

    year = None
    date_str = meta.get("creationDate", "")
    if date_str and len(date_str) >= 6:
        try:
            # PDF date format: D:YYYYMMDDHHmmSS
            year_str = date_str.replace("D:", "")[:4]
            year = int(year_str)
        except (ValueError, IndexError):
            pass

    # Extract text page by page
    pages_text = []
    for page in doc:
        text = page.get_text("text")
        pages_text.append(text)

    raw_text = "\n\n".join(pages_text)
    doc.close()

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=authors,
        year=year,
        source_path=str(path.resolve()),
        ingested_at=datetime.now(),
        raw_text=raw_text,
    )
