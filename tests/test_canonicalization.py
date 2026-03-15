"""Test canonicalization components."""
import os
import tempfile

from resmem.canonicalization.candidate_retriever import CandidateRetriever
from resmem.canonicalization.equivalence_decider import CandidateMatch, decide
from resmem.models.unit import EquivalenceDecision


def test_candidate_retriever_add_and_search():
    r = CandidateRetriever()
    # Add some embeddings
    import numpy as np
    emb1 = np.random.randn(384).astype(np.float32)
    emb1 = (emb1 / np.linalg.norm(emb1)).tolist()
    emb2 = np.random.randn(384).astype(np.float32)
    emb2 = (emb2 / np.linalg.norm(emb2)).tolist()

    r.add("n1", emb1)
    r.add("n2", emb2)
    assert r.size == 2

    results = r.search(emb1, top_k=2)
    assert len(results) == 2
    # The most similar to emb1 should be itself
    assert results[0][0] == "n1"
    assert results[0][1] > 0.99


def test_candidate_retriever_save_load():
    with tempfile.TemporaryDirectory() as d:
        r = CandidateRetriever()
        r._index_path = os.path.join(d, "test.index")
        r._ids_path = r._index_path + ".ids"

        import numpy as np
        emb = np.random.randn(384).astype(np.float32)
        emb = (emb / np.linalg.norm(emb)).tolist()
        r.add("n1", emb)
        r.save()

        r2 = CandidateRetriever()
        r2._index_path = os.path.join(d, "test.index")
        r2._ids_path = r2._index_path + ".ids"
        assert r2.load() is True
        assert r2.size == 1


def test_decide_create_when_no_candidates():
    result = decide("new concept", [])
    assert result.decision == EquivalenceDecision.CREATE


def test_decide_merge_high_similarity():
    candidates = [
        CandidateMatch(node_id="n1", similarity=0.95),
    ]
    result = decide("test", candidates, auto_merge_threshold=0.92)
    assert result.decision == EquivalenceDecision.MERGE
    assert result.target_node_id == "n1"
    assert not result.needs_review


def test_decide_review_medium_similarity():
    candidates = [
        CandidateMatch(node_id="n1", similarity=0.85),
    ]
    result = decide("test", candidates, auto_merge_threshold=0.92, review_threshold=0.75)
    assert result.needs_review is True
    assert result.target_node_id == "n1"


def test_decide_create_low_similarity():
    candidates = [
        CandidateMatch(node_id="n1", similarity=0.5),
    ]
    result = decide("test", candidates, review_threshold=0.75)
    assert result.decision == EquivalenceDecision.CREATE
