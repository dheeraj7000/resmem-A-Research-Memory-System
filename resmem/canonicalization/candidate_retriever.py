"""FAISS-based candidate retrieval for canonicalization."""
from pathlib import Path

import faiss
import numpy as np

from resmem.config import settings


class CandidateRetriever:
    """Maintains a FAISS index for fast similarity search over canonical nodes."""

    def __init__(self):
        self.dim = settings.embedding_dim
        self.index = faiss.IndexFlatIP(self.dim)  # Inner product on L2-normed = cosine
        self.node_ids: list[str] = []
        self._index_path = settings.faiss_index_path
        self._ids_path = self._index_path + ".ids"

    def add(self, node_id: str, embedding: list[float]) -> None:
        """Add a single embedding to the index."""
        vec = np.array([embedding], dtype=np.float32)
        self.index.add(vec)
        self.node_ids.append(node_id)

    def search(self, embedding: list[float], top_k: int | None = None) -> list[tuple[str, float]]:
        """Search for the top-k most similar nodes.

        Returns list of (node_id, similarity_score) tuples, sorted by descending similarity.
        """
        if self.index.ntotal == 0:
            return []

        k = min(top_k or settings.candidate_top_k, self.index.ntotal)
        vec = np.array([embedding], dtype=np.float32)
        scores, indices = self.index.search(vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.node_ids):
                results.append((self.node_ids[idx], float(score)))
        return results

    def remove(self, node_id: str) -> None:
        """Remove a node from the index by rebuilding without it.

        Note: FAISS IndexFlat doesn't support removal, so we rebuild.
        """
        if node_id not in self.node_ids:
            return
        idx = self.node_ids.index(node_id)
        # Reconstruct all vectors
        all_vecs = np.zeros((self.index.ntotal, self.dim), dtype=np.float32)
        for i in range(self.index.ntotal):
            all_vecs[i] = self.index.reconstruct(i)
        # Remove the vector and id
        keep_mask = list(range(self.index.ntotal))
        keep_mask.remove(idx)
        new_vecs = all_vecs[keep_mask]
        new_ids = [nid for i, nid in enumerate(self.node_ids) if i != idx]
        # Rebuild
        self.index = faiss.IndexFlatIP(self.dim)
        if len(new_vecs) > 0:
            self.index.add(new_vecs)
        self.node_ids = new_ids

    def save(self) -> None:
        """Persist the FAISS index and node IDs to disk."""
        Path(self._index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, self._index_path)
        with open(self._ids_path, "w") as f:
            f.write("\n".join(self.node_ids))

    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        if not Path(self._index_path).exists():
            return False
        try:
            self.index = faiss.read_index(self._index_path)
            with open(self._ids_path) as f:
                self.node_ids = [line.strip() for line in f if line.strip()]
            return True
        except Exception:
            return False

    @property
    def size(self) -> int:
        return self.index.ntotal
