"""NetworkX-based graph memory store with typed nodes and edges."""
import json
from typing import Any

import networkx as nx

from resmem.models.graph import CanonicalNode, Edge, EdgeType
from resmem.storage.database import Database


class MemoryGraph:
    """Typed directed graph wrapping NetworkX for research memory."""

    def __init__(self, db: Database | None = None):
        self.graph = nx.DiGraph()
        self.db = db

    def add_node(self, node: CanonicalNode) -> None:
        """Add a canonical node to the graph."""
        self.graph.add_node(
            node.node_id,
            unit_type=node.unit_type,
            canonical_content=node.canonical_content,
            source_unit_ids=node.source_unit_ids,
            paper_ids=node.paper_ids,
            validation_status=node.validation_status,
        )

    def add_edge(self, edge: Edge) -> None:
        """Add a typed edge between nodes."""
        # Ensure both nodes exist
        if not self.graph.has_node(edge.source_node_id):
            self.graph.add_node(edge.source_node_id)
        if not self.graph.has_node(edge.target_node_id):
            self.graph.add_node(edge.target_node_id)

        self.graph.add_edge(
            edge.source_node_id,
            edge.target_node_id,
            edge_id=edge.edge_id,
            edge_type=edge.edge_type.value if hasattr(edge.edge_type, "value") else edge.edge_type,
            weight=edge.weight,
            evidence=edge.evidence,
            paper_id=edge.paper_id,
        )

    def get_neighbors(
        self,
        node_id: str,
        edge_type: EdgeType | None = None,
        depth: int = 1,
        direction: str = "both",
    ) -> list[dict[str, Any]]:
        """Get neighboring nodes with optional type filtering and depth."""
        if not self.graph.has_node(node_id):
            return []

        visited = set()
        current_layer = {node_id}
        results = []

        for d in range(depth):
            next_layer = set()
            for nid in current_layer:
                # Outgoing
                if direction in ("both", "out"):
                    for _, target, data in self.graph.out_edges(nid, data=True):
                        if target not in visited and target != node_id:
                            if edge_type is None or data.get("edge_type") == edge_type.value:
                                results.append({
                                    "node_id": target,
                                    "edge_type": data.get("edge_type"),
                                    "depth": d + 1,
                                    "direction": "out",
                                    **self.graph.nodes.get(target, {}),
                                })
                                next_layer.add(target)
                # Incoming
                if direction in ("both", "in"):
                    for source, _, data in self.graph.in_edges(nid, data=True):
                        if source not in visited and source != node_id:
                            if edge_type is None or data.get("edge_type") == edge_type.value:
                                results.append({
                                    "node_id": source,
                                    "edge_type": data.get("edge_type"),
                                    "depth": d + 1,
                                    "direction": "in",
                                    **self.graph.nodes.get(source, {}),
                                })
                                next_layer.add(source)

                visited.add(nid)
            current_layer = next_layer - visited

        return results

    def get_neighborhood_ids(self, node_id: str, depth: int = 1) -> list[str]:
        """Get just the node IDs in a neighborhood."""
        neighbors = self.get_neighbors(node_id, depth=depth)
        return list({n["node_id"] for n in neighbors})

    def get_node_data(self, node_id: str) -> dict | None:
        """Get node attributes."""
        if not self.graph.has_node(node_id):
            return None
        return dict(self.graph.nodes[node_id])

    def get_edges_between(self, source_id: str, target_id: str) -> list[dict]:
        """Get edges between two specific nodes."""
        if not self.graph.has_edge(source_id, target_id):
            return []
        return [dict(self.graph.edges[source_id, target_id])]

    def get_subgraph(self, node_ids: list[str]) -> "MemoryGraph":
        """Extract a subgraph containing the specified nodes."""
        sub = MemoryGraph()
        sub.graph = self.graph.subgraph(node_ids).copy()
        return sub

    def get_all_node_ids(self) -> list[str]:
        """Get all node IDs in the graph."""
        return list(self.graph.nodes)

    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def degree_centrality(self) -> dict[str, float]:
        """Compute degree centrality for all nodes."""
        if self.graph.number_of_nodes() == 0:
            return {}
        return nx.degree_centrality(self.graph)

    # --- Persistence ---

    def load_from_db(self, db: Database) -> None:
        """Load the full graph from the database."""
        self.db = db
        nodes = db.get_all_canonical_nodes()
        for n in nodes:
            self.graph.add_node(
                n["node_id"],
                unit_type=n["unit_type"],
                canonical_content=n["canonical_content"],
                source_unit_ids=json.loads(n["source_unit_ids"]),
                paper_ids=json.loads(n["paper_ids"]),
                validation_status=n["validation_status"],
            )

        edges = db.get_all_edges()
        for e in edges:
            self.graph.add_edge(
                e["source_node_id"],
                e["target_node_id"],
                edge_id=e["edge_id"],
                edge_type=e["edge_type"],
                weight=e["weight"],
                evidence=e["evidence"],
                paper_id=e["paper_id"],
            )

    def sync_node_to_db(self, node_id: str) -> None:
        """Write a single node's edges to the database."""
        if self.db is None:
            return
        for _, target, data in self.graph.out_edges(node_id, data=True):
            edge = Edge(
                edge_id=data["edge_id"],
                source_node_id=node_id,
                target_node_id=target,
                edge_type=EdgeType(data["edge_type"]),
                weight=data.get("weight", 1.0),
                evidence=data.get("evidence"),
                paper_id=data.get("paper_id"),
            )
            self.db.save_edge(edge)
