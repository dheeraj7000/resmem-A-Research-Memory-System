"""SQLite database manager with schema initialization and helpers."""
import json
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path

from resmem.config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',
    year INTEGER,
    venue TEXT,
    source_path TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL,
    raw_text TEXT DEFAULT '',
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS sections (
    section_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id),
    heading TEXT NOT NULL,
    text TEXT NOT NULL,
    start_page INTEGER DEFAULT 0,
    end_page INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS atomic_units (
    unit_id TEXT PRIMARY KEY,
    unit_type TEXT NOT NULL,
    content TEXT NOT NULL,
    provenance TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL,
    validated INTEGER DEFAULT 0,
    canonical_node_id TEXT
);

CREATE TABLE IF NOT EXISTS canonical_nodes (
    node_id TEXT PRIMARY KEY,
    unit_type TEXT NOT NULL,
    canonical_content TEXT NOT NULL,
    source_unit_ids TEXT NOT NULL DEFAULT '[]',
    embedding BLOB NOT NULL,
    paper_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    validation_status TEXT DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS edges (
    edge_id TEXT PRIMARY KEY,
    source_node_id TEXT NOT NULL REFERENCES canonical_nodes(node_id),
    target_node_id TEXT NOT NULL REFERENCES canonical_nodes(node_id),
    edge_type TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    evidence TEXT,
    paper_id TEXT
);

CREATE TABLE IF NOT EXISTS index_metadata (
    node_id TEXT PRIMARY KEY REFERENCES canonical_nodes(node_id),
    graph_neighborhood TEXT NOT NULL DEFAULT '[]',
    domain_tags TEXT NOT NULL DEFAULT '[]',
    structural_tags TEXT NOT NULL DEFAULT '[]'
);
"""

FTS_SCHEMA_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS page_index USING fts5(
    node_id,
    content,
    structural_tags,
    domain_tags,
    tokenize='porter unicode61'
);
"""


class Database:
    """SQLite database manager."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.db_path
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Initialize all database tables."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.executescript(FTS_SCHEMA_SQL)

    # --- Embedding helpers ---

    @staticmethod
    def pack_embedding(embedding: list[float]) -> bytes:
        """Pack a float list into a compact binary BLOB."""
        return struct.pack(f"{len(embedding)}f", *embedding)

    @staticmethod
    def unpack_embedding(blob: bytes, dim: int | None = None) -> list[float]:
        """Unpack a binary BLOB into a float list."""
        if dim is None:
            dim = len(blob) // 4
        return list(struct.unpack(f"{dim}f", blob))

    # --- Paper CRUD ---

    def save_paper(self, paper) -> None:
        """Save a Paper model to the database."""
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO papers
                   (paper_id, title, authors, year, venue, source_path, ingested_at, raw_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    paper.paper_id,
                    paper.title,
                    json.dumps(paper.authors),
                    paper.year,
                    paper.venue,
                    paper.source_path,
                    paper.ingested_at.isoformat(),
                    paper.raw_text,
                ),
            )
            for section in paper.sections:
                conn.execute(
                    """INSERT OR REPLACE INTO sections
                       (section_id, paper_id, heading, text, start_page, end_page)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        section.section_id,
                        paper.paper_id,
                        section.heading,
                        section.text,
                        section.start_page,
                        section.end_page,
                    ),
                )

    def get_paper(self, paper_id: str):
        """Load a Paper by ID. Returns dict or None."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if not row:
                return None
            sections = conn.execute(
                "SELECT * FROM sections WHERE paper_id = ?", (paper_id,)
            ).fetchall()
            return {"paper": dict(row), "sections": [dict(s) for s in sections]}

    # --- Atomic Unit CRUD ---

    def save_unit(self, unit) -> None:
        """Save an AtomicUnit to the database."""
        embedding_blob = None
        if unit.embedding:
            embedding_blob = self.pack_embedding(unit.embedding)
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO atomic_units
                   (unit_id, unit_type, content, provenance, embedding,
                    created_at, validated, canonical_node_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    unit.unit_id,
                    unit.unit_type.value if hasattr(unit.unit_type, "value") else unit.unit_type,
                    unit.content,
                    unit.provenance.model_dump_json(),
                    embedding_blob,
                    unit.created_at.isoformat(),
                    int(unit.validated),
                    unit.canonical_node_id,
                ),
            )

    def get_units_by_paper(self, paper_id: str) -> list[dict]:
        """Get all atomic units for a paper."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT * FROM atomic_units
                   WHERE json_extract(provenance, '$.paper_id') = ?""",
                (paper_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_uncanonicalized_units(self) -> list[dict]:
        """Get units that haven't been canonicalized yet."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM atomic_units WHERE canonical_node_id IS NULL"
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Canonical Node CRUD ---

    def save_canonical_node(self, node) -> None:
        """Save a CanonicalNode to the database."""
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO canonical_nodes
                   (node_id, unit_type, canonical_content, source_unit_ids,
                    embedding, paper_ids, created_at, updated_at, validation_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    node.node_id,
                    node.unit_type,
                    node.canonical_content,
                    json.dumps(node.source_unit_ids),
                    self.pack_embedding(node.embedding),
                    json.dumps(node.paper_ids),
                    node.created_at.isoformat(),
                    node.updated_at.isoformat(),
                    node.validation_status,
                ),
            )

    def get_canonical_node(self, node_id: str) -> dict | None:
        """Load a canonical node by ID."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM canonical_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_all_canonical_nodes(self) -> list[dict]:
        """Load all canonical nodes."""
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM canonical_nodes").fetchall()
            return [dict(r) for r in rows]

    # --- Edge CRUD ---

    def save_edge(self, edge) -> None:
        """Save an Edge to the database."""
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO edges
                   (edge_id, source_node_id, target_node_id, edge_type,
                    weight, evidence, paper_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    edge.edge_id,
                    edge.source_node_id,
                    edge.target_node_id,
                    edge.edge_type.value if hasattr(edge.edge_type, "value") else edge.edge_type,
                    edge.weight,
                    edge.evidence,
                    edge.paper_id,
                ),
            )

    def get_edges_for_node(self, node_id: str) -> list[dict]:
        """Get all edges connected to a node."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT * FROM edges
                   WHERE source_node_id = ? OR target_node_id = ?""",
                (node_id, node_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_edges(self) -> list[dict]:
        """Load all edges."""
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM edges").fetchall()
            return [dict(r) for r in rows]

    # --- Index CRUD ---

    def upsert_index_entry(self, node_id: str, content: str,
                           structural_tags: list[str],
                           domain_tags: list[str],
                           graph_neighborhood: list[str]) -> None:
        """Insert or update a PageIndex entry."""
        struct_str = " ".join(structural_tags)
        domain_str = " ".join(domain_tags)
        with self.connect() as conn:
            # FTS5 table
            existing = conn.execute(
                "SELECT node_id FROM page_index WHERE node_id = ?",
                (node_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    """UPDATE page_index SET content = ?, structural_tags = ?,
                       domain_tags = ? WHERE node_id = ?""",
                    (content, struct_str, domain_str, node_id),
                )
            else:
                conn.execute(
                    "INSERT INTO page_index (node_id, content, structural_tags, domain_tags) VALUES (?, ?, ?, ?)",
                    (node_id, content, struct_str, domain_str),
                )
            # Metadata table
            conn.execute(
                """INSERT OR REPLACE INTO index_metadata
                   (node_id, graph_neighborhood, domain_tags, structural_tags)
                   VALUES (?, ?, ?, ?)""",
                (
                    node_id,
                    json.dumps(graph_neighborhood),
                    json.dumps(domain_tags),
                    json.dumps(structural_tags),
                ),
            )

    def search_index(self, query: str, limit: int = 20) -> list[dict]:
        """Search the FTS5 page index."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT node_id, rank FROM page_index
                   WHERE page_index MATCH ? ORDER BY rank LIMIT ?""",
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Stats ---

    def get_stats(self) -> dict:
        """Get system statistics."""
        with self.connect() as conn:
            papers = conn.execute("SELECT COUNT(*) as c FROM papers").fetchone()["c"]
            units = conn.execute("SELECT COUNT(*) as c FROM atomic_units").fetchone()["c"]
            nodes = conn.execute("SELECT COUNT(*) as c FROM canonical_nodes").fetchone()["c"]
            edges = conn.execute("SELECT COUNT(*) as c FROM edges").fetchone()["c"]
            return {
                "papers": papers,
                "atomic_units": units,
                "canonical_nodes": nodes,
                "edges": edges,
                "compression_ratio": nodes / units if units > 0 else 0.0,
            }
