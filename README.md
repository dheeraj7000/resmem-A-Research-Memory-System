# ResMem - Research Memory System

A CLI tool that ingests research papers (PDFs), decomposes them into atomic knowledge units (methods, evaluations, claims), and builds a queryable knowledge graph with semantic search.

## Features

- **PDF Ingestion** - Extract text and metadata from research papers using PyMuPDF
- **Atomic Decomposition** - Break papers into structured units: Core Methods, Evaluation Strategies, and Main Claims
- **Canonicalization** - Deduplicate and merge equivalent concepts across papers using sentence embeddings + FAISS
- **Knowledge Graph** - Build a NetworkX graph linking related concepts with typed edges (supports, evaluates, extends, contradicts)
- **Semantic Search** - Query your research memory with natural language using vector similarity + graph expansion
- **Full-Text Index** - SQLite FTS5-backed page index with structural and domain tags
- **LLM-Powered Decomposition (Optional)** - Use NVIDIA NIM API for higher-quality unit extraction with LLM reasoning

## Prerequisites

- Python 3.11 or higher
- pip

## Installation

### 1. Clone the repository

```bash
git clone git@github.com:dheeraj7000/resmem-A-Research-Memory-System.git
cd resmem-A-Research-Memory-System
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the package

```bash
# Install in editable mode (for development)
pip install -e ".[dev]"

# Or install normally
pip install .

# With optional NVIDIA NIM LLM support
pip install -e ".[llm]"

# Both dev and LLM extras
pip install -e ".[dev,llm]"
```

This installs the `resmem` CLI and all dependencies:
- `pydantic` / `pydantic-settings` - Data models and config
- `typer` / `rich` - CLI framework and terminal output
- `PyMuPDF` - PDF text extraction
- `sentence-transformers` - Embedding model (`all-MiniLM-L6-v2`)
- `faiss-cpu` - Vector similarity search
- `networkx` - Knowledge graph
- `numpy` - Numerical operations

### 4. Initialize the database

```bash
resmem init
```

This creates the SQLite database and required directories under `data/`.

## Usage

### Ingest a single paper

```bash
resmem ingest path/to/paper.pdf
```

### Batch ingest a directory of PDFs

```bash
resmem ingest-dir path/to/papers/
```

### Decompose papers into atomic units

```bash
# Decompose a specific paper (heuristic mode)
resmem decompose --paper-id <PAPER_ID>

# Decompose all ingested papers
resmem decompose --all

# Use NVIDIA NIM LLM for higher-quality extraction
resmem decompose --all --llm
```

### Canonicalize atomic units

Deduplicates and merges equivalent units across papers:

```bash
# Process all uncanonicalized units
resmem canonicalize --pending

# Process a specific unit
resmem canonicalize --unit-id <UNIT_ID>
```

### Interactive review

Review borderline canonicalization decisions (similarity between the auto-merge and review thresholds):

```bash
resmem review
```

### Full pipeline (ingest + decompose + canonicalize)

Process a paper end-to-end in one command:

```bash
# Single paper
resmem pipeline path/to/paper.pdf

# Directory of papers
resmem pipeline-dir path/to/papers/

# With LLM-powered decomposition
resmem pipeline path/to/paper.pdf --llm
resmem pipeline-dir path/to/papers/ --llm
```

### Query your research memory

```bash
# Natural language query
resmem query "attention mechanisms in transformers"

# Filter by unit type
resmem query "dropout regularization" --type core_method

# Adjust number of results
resmem query "BLEU score evaluation" --top-k 20
```

### View statistics

```bash
# System stats (papers, units, nodes, edges, compression ratio)
resmem stats

# Graph topology stats (centrality, top nodes)
resmem graph-stats
```

### Explore graph neighbors

```bash
# Show direct neighbors of a node
resmem neighbors <NODE_ID>

# Expand to depth 2
resmem neighbors <NODE_ID> --depth 2
```

## NVIDIA NIM LLM Setup (Optional)

The default decomposition uses rule-based heuristics. For higher-quality extraction, you can use NVIDIA NIM's LLM API.

### 1. Get an API key

Sign up at [https://build.nvidia.com](https://build.nvidia.com) and generate an API key.

### 2. Install the LLM extra

```bash
pip install -e ".[llm]"
```

### 3. Set your API key

```bash
export RESMEM_NIM_API_KEY="nvapi-your-key-here"
```

### 4. Use the `--llm` flag

```bash
resmem decompose --all --llm
resmem pipeline path/to/paper.pdf --llm
resmem pipeline-dir path/to/papers/ --llm
```

### Changing the model

You can use any model available on NVIDIA NIM:

```bash
export RESMEM_NIM_MODEL="meta/llama-3.1-405b-instruct"
```

### Using a self-hosted NIM endpoint

If running NIM locally or on your own infrastructure:

```bash
export RESMEM_NIM_BASE_URL="http://localhost:8000/v1"
```

## Configuration

All settings can be overridden via environment variables with the `RESMEM_` prefix:

| Setting | Default | Env Variable |
|---|---|---|
| Data directory | `data` | `RESMEM_DATA_DIR` |
| Database path | `data/resmem.db` | `RESMEM_DB_PATH` |
| FAISS index path | `data/faiss_index/units.index` | `RESMEM_FAISS_INDEX_PATH` |
| Embedding model | `all-MiniLM-L6-v2` | `RESMEM_EMBEDDING_MODEL` |
| Embedding dimension | `384` | `RESMEM_EMBEDDING_DIM` |
| Auto-merge threshold | `0.92` | `RESMEM_AUTO_MERGE_THRESHOLD` |
| Review threshold | `0.75` | `RESMEM_REVIEW_THRESHOLD` |
| Retrieval top-k | `20` | `RESMEM_RETRIEVAL_TOP_K` |
| Graph expansion depth | `2` | `RESMEM_GRAPH_EXPANSION_DEPTH` |
| NIM API key | *(required for `--llm`)* | `RESMEM_NIM_API_KEY` |
| NIM base URL | `https://integrate.api.nvidia.com/v1` | `RESMEM_NIM_BASE_URL` |
| NIM model | `meta/llama-3.1-70b-instruct` | `RESMEM_NIM_MODEL` |
| NIM temperature | `0.3` | `RESMEM_NIM_TEMPERATURE` |
| NIM max tokens | `2048` | `RESMEM_NIM_MAX_TOKENS` |

## Project Structure

```
resmem/
├── cli.py                  # Typer CLI entry point
├── config.py               # Pydantic settings with env overrides
├── models/
│   ├── paper.py            # Paper and Section models
│   ├── unit.py             # AtomicUnit, Provenance, UnitType
│   ├── graph.py            # CanonicalNode, Edge, EdgeType
│   └── index.py            # PageEntry model
├── ingestion/
│   ├── pdf_extractor.py    # PyMuPDF-based PDF extraction
│   ├── section_segmenter.py# Section boundary detection
│   └── citation_parser.py  # Citation extraction
├── decomposition/
│   ├── decomposer.py       # Heuristic-based unit extraction
│   └── llm_decomposer.py   # NVIDIA NIM LLM-powered extraction
├── canonicalization/
│   ├── embedder.py         # Sentence-transformer embeddings
│   ├── candidate_retriever.py # FAISS nearest-neighbor lookup
│   ├── equivalence_decider.py # Merge/link/create decisions
│   └── canonicalizer.py    # Orchestrates canonicalization
├── graph/
│   └── memory_graph.py     # NetworkX graph wrapper
├── index/
│   └── page_index.py       # FTS5 page index manager
├── retrieval/
│   └── pipeline.py         # Query pipeline (vector + graph + FTS)
├── llm/
│   └── nim_client.py       # NVIDIA NIM API client (OpenAI-compatible)
└── storage/
    └── database.py         # SQLite database manager
```

## Running Tests

```bash
pytest
pytest --cov=resmem
```

## License

MIT
