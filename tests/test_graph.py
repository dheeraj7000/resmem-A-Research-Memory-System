"""Test graph memory store."""
from resmem.models.graph import CanonicalNode, Edge, EdgeType
from resmem.graph.memory_graph import MemoryGraph


def test_add_node():
    g = MemoryGraph()
    node = CanonicalNode(
        node_id="n1",
        unit_type="core_method",
        canonical_content="Self-attention",
        embedding=[0.1] * 384,
    )
    g.add_node(node)
    assert g.node_count() == 1


def test_add_edge():
    g = MemoryGraph()
    for nid in ["n1", "n2"]:
        g.add_node(CanonicalNode(
            node_id=nid, unit_type="core_method",
            canonical_content=f"Node {nid}", embedding=[0.1] * 384,
        ))
    edge = Edge(
        edge_id="e1", source_node_id="n1", target_node_id="n2",
        edge_type=EdgeType.IMPROVES,
    )
    g.add_edge(edge)
    assert g.edge_count() == 1


def test_get_neighbors():
    g = MemoryGraph()
    for nid in ["n1", "n2", "n3"]:
        g.add_node(CanonicalNode(
            node_id=nid, unit_type="core_method",
            canonical_content=f"Node {nid}", embedding=[0.1] * 384,
        ))
    g.add_edge(Edge(
        edge_id="e1", source_node_id="n1", target_node_id="n2",
        edge_type=EdgeType.USES,
    ))
    g.add_edge(Edge(
        edge_id="e2", source_node_id="n2", target_node_id="n3",
        edge_type=EdgeType.IMPROVES,
    ))

    nbrs = g.get_neighbors("n1", depth=1)
    assert len(nbrs) == 1
    assert nbrs[0]["node_id"] == "n2"

    nbrs_deep = g.get_neighbors("n1", depth=2)
    node_ids = {n["node_id"] for n in nbrs_deep}
    assert "n2" in node_ids
    assert "n3" in node_ids


def test_filter_by_edge_type():
    g = MemoryGraph()
    for nid in ["n1", "n2", "n3"]:
        g.add_node(CanonicalNode(
            node_id=nid, unit_type="core_method",
            canonical_content=f"Node {nid}", embedding=[0.1] * 384,
        ))
    g.add_edge(Edge(
        edge_id="e1", source_node_id="n1", target_node_id="n2",
        edge_type=EdgeType.USES,
    ))
    g.add_edge(Edge(
        edge_id="e2", source_node_id="n1", target_node_id="n3",
        edge_type=EdgeType.CONTRADICTS,
    ))

    uses = g.get_neighbors("n1", edge_type=EdgeType.USES)
    assert len(uses) == 1
    assert uses[0]["node_id"] == "n2"


def test_load_from_db(db):
    # Save nodes and edges via db
    for nid in ["n1", "n2"]:
        node = CanonicalNode(
            node_id=nid, unit_type="core_method",
            canonical_content=f"Node {nid}", embedding=[0.1] * 384,
        )
        db.save_canonical_node(node)
    edge = Edge(
        edge_id="e1", source_node_id="n1", target_node_id="n2",
        edge_type=EdgeType.IMPROVES,
    )
    db.save_edge(edge)

    g = MemoryGraph()
    g.load_from_db(db)
    assert g.node_count() == 2
    assert g.edge_count() == 1
