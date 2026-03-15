"""Shared test fixtures."""
import os
import tempfile
from pathlib import Path

import pytest

from resmem.config import Settings
from resmem.storage.database import Database


@pytest.fixture
def tmp_dir():
    """Create a temporary directory for test data."""
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def db(tmp_dir):
    """Create a test database."""
    db_path = os.path.join(tmp_dir, "test.db")
    database = Database(db_path=db_path)
    database.init_schema()
    return database


@pytest.fixture
def sample_paper():
    """Create a sample Paper for testing."""
    from resmem.models.paper import Paper, Section

    return Paper(
        paper_id="test123",
        title="Attention Is All You Need",
        authors=["Vaswani", "Shazeer", "Parmar"],
        year=2017,
        source_path="/tmp/attention.pdf",
        sections=[
            Section(
                section_id="test123_s0",
                heading="Abstract",
                text="We propose a new simple network architecture, the Transformer, "
                     "based solely on attention mechanisms. Our model achieves "
                     "state-of-the-art results on machine translation benchmarks.",
            ),
            Section(
                section_id="test123_s1",
                heading="Introduction",
                text="Recurrent neural networks have been the dominant approach. "
                     "We propose a novel architecture that relies entirely on attention. "
                     "This work introduces the Transformer model.",
            ),
            Section(
                section_id="test123_s2",
                heading="Method",
                text="The Transformer uses multi-head self-attention and positional encoding. "
                     "The encoder consists of stacked layers of self-attention and feed-forward networks. "
                     "We use scaled dot-product attention as the core mechanism.",
            ),
            Section(
                section_id="test123_s3",
                heading="Experiments",
                text="We evaluate on WMT 2014 English-to-German and English-to-French translation. "
                     "Our model achieves 28.4 BLEU on English-to-German, outperforming all previous models. "
                     "We perform ablation studies on the number of attention heads.",
            ),
            Section(
                section_id="test123_s4",
                heading="Conclusion",
                text="We presented the Transformer, a model based entirely on attention. "
                     "It achieves state-of-the-art on translation tasks with less training time.",
            ),
        ],
        raw_text="Abstract\nWe propose...\nMethod\nThe Transformer...",
    )
