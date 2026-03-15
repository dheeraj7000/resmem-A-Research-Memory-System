"""Configuration settings for the Research Memory System."""
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """System-wide configuration with environment variable overrides."""

    # Paths
    data_dir: str = "data"
    db_path: str = "data/resmem.db"
    faiss_index_path: str = "data/faiss_index/units.index"
    papers_dir: str = "data/papers"

    # Embedding model
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Canonicalization thresholds
    auto_merge_threshold: float = 0.92
    review_threshold: float = 0.75
    candidate_top_k: int = 10

    # Decomposition
    extract_types: list[str] = ["core_method", "evaluation_strategy", "main_claim"]

    # Retrieval
    retrieval_top_k: int = 20
    graph_expansion_depth: int = 2

    # NVIDIA NIM LLM (optional)
    nim_api_key: str = ""
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_model: str = "meta/llama-3.1-70b-instruct"
    nim_temperature: float = 0.3
    nim_max_tokens: int = 2048

    model_config = {"env_prefix": "RESMEM_"}

    def ensure_dirs(self) -> None:
        """Create necessary directories."""
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.faiss_index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.papers_dir).mkdir(parents=True, exist_ok=True)


settings = Settings()
