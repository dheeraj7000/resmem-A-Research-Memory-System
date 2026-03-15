"""Test database operations."""
import json

from resmem.models.paper import Paper, Section
from resmem.models.unit import AtomicUnit, Provenance, UnitType
from resmem.models.graph import CanonicalNode, Edge, EdgeType
from resmem.storage.database import Database


def test_init_schema(db):
    with db.connect() as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        names = {t["name"] for t in tables}
        assert "papers" in names
        assert "sections" in names
        assert "atomic_units" in names
        assert "canonical_nodes" in names
        assert "edges" in names


def test_save_and_get_paper(db, sample_paper):
    db.save_paper(sample_paper)
    data = db.get_paper(sample_paper.paper_id)
    assert data is not None
    assert data["paper"]["title"] == "Attention Is All You Need"
    assert len(data["sections"]) == 5


def test_pack_unpack_embedding(db):
    emb = [0.1 * i for i in range(384)]
    blob = db.pack_embedding(emb)
    result = db.unpack_embedding(blob, 384)
    for a, b in zip(emb, result):
        assert abs(a - b) < 1e-5


def test_save_and_get_unit(db):
    prov = Provenance(paper_id="p1", section_id="s1", source_text="test")
    unit = AtomicUnit(
        unit_id="u1",
        unit_type=UnitType.CORE_METHOD,
        content="Multi-head self-attention mechanism",
        provenance=prov,
        embedding=[0.1] * 384,
    )
    db.save_unit(unit)
    units = db.get_units_by_paper("p1")
    assert len(units) == 1
    assert units[0]["content"] == "Multi-head self-attention mechanism"


def test_save_canonical_node(db):
    node = CanonicalNode(
        node_id="n1",
        unit_type="core_method",
        canonical_content="Transformer attention",
        source_unit_ids=["u1"],
        embedding=[0.1] * 384,
        paper_ids=["p1"],
    )
    db.save_canonical_node(node)
    result = db.get_canonical_node("n1")
    assert result is not None
    assert result["canonical_content"] == "Transformer attention"


def test_save_edge(db):
    # Create nodes first
    for nid in ["n1", "n2"]:
        node = CanonicalNode(
            node_id=nid,
            unit_type="core_method",
            canonical_content=f"Node {nid}",
            embedding=[0.1] * 384,
        )
        db.save_canonical_node(node)

    edge = Edge(
        edge_id="e1",
        source_node_id="n1",
        target_node_id="n2",
        edge_type=EdgeType.IMPROVES,
    )
    db.save_edge(edge)
    edges = db.get_edges_for_node("n1")
    assert len(edges) == 1
    assert edges[0]["edge_type"] == "improves"


def test_stats(db, sample_paper):
    db.save_paper(sample_paper)
    s = db.get_stats()
    assert s["papers"] == 1
    assert s["atomic_units"] == 0


def test_fts_index(db):
    node = CanonicalNode(
        node_id="n1",
        unit_type="core_method",
        canonical_content="Transformer attention mechanism",
        embedding=[0.1] * 384,
    )
    db.save_canonical_node(node)
    db.upsert_index_entry(
        "n1", "Transformer attention mechanism",
        ["method"], ["nlp", "transformer"], ["n2"]
    )
    results = db.search_index("transformer attention")
    assert len(results) > 0
    assert results[0]["node_id"] == "n1"
