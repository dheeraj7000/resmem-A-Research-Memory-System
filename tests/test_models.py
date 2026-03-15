"""Test data models."""
from resmem.models.paper import Paper, Section, Citation
from resmem.models.unit import AtomicUnit, UnitType, Provenance, EquivalenceDecision
from resmem.models.graph import CanonicalNode, Edge, EdgeType
from resmem.models.index import IndexEntry, StructuralTag


def test_paper_model():
    p = Paper(paper_id="abc", title="Test Paper", source_path="/tmp/test.pdf")
    assert p.paper_id == "abc"
    assert p.sections == []
    assert p.authors == []


def test_unit_types():
    assert UnitType.CORE_METHOD.value == "core_method"
    assert UnitType.EVALUATION_STRATEGY.value == "evaluation_strategy"
    assert UnitType.MAIN_CLAIM.value == "main_claim"


def test_atomic_unit():
    prov = Provenance(paper_id="p1", section_id="s1", source_text="test")
    unit = AtomicUnit(
        unit_id="u1",
        unit_type=UnitType.CORE_METHOD,
        content="A novel transformer architecture",
        provenance=prov,
    )
    assert unit.unit_id == "u1"
    assert unit.embedding is None
    assert unit.validated is False


def test_canonical_node():
    node = CanonicalNode(
        node_id="n1",
        unit_type="core_method",
        canonical_content="Transformer attention mechanism",
        embedding=[0.1] * 384,
    )
    assert node.node_id == "n1"
    assert node.validation_status == "pending"


def test_edge_types():
    assert EdgeType.USES.value == "uses"
    assert EdgeType.IMPROVES.value == "improves"
    assert EdgeType.CONTRADICTS.value == "contradicts"


def test_equivalence_decisions():
    assert EquivalenceDecision.MERGE.value == "merge"
    assert EquivalenceDecision.LINK.value == "link"
    assert EquivalenceDecision.CREATE.value == "create"
