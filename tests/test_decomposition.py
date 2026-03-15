"""Test decomposition of papers into atomic units."""
from resmem.decomposition.decomposer import decompose
from resmem.models.unit import UnitType


def test_decompose_paper(sample_paper):
    units = decompose(sample_paper)
    assert len(units) == 3

    types = {u.unit_type for u in units}
    assert UnitType.CORE_METHOD in types
    assert UnitType.EVALUATION_STRATEGY in types
    assert UnitType.MAIN_CLAIM in types


def test_decompose_method_content(sample_paper):
    units = decompose(sample_paper)
    method = [u for u in units if u.unit_type == UnitType.CORE_METHOD][0]
    assert "attention" in method.content.lower() or "transformer" in method.content.lower()


def test_decompose_provenance(sample_paper):
    units = decompose(sample_paper)
    for unit in units:
        assert unit.provenance.paper_id == sample_paper.paper_id
        assert unit.provenance.section_id.startswith(sample_paper.paper_id)
        assert len(unit.provenance.source_text) > 0
