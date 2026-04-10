# session-behavior-analysis-qa

A Python QA framework for validating an AI-powered session anomaly detection pipeline. Covers end-to-end test engineering for nondeterministic ML systems: S3 ingestion, schema validation, behavioral feature extraction, Isolation Forest scoring, ChromaDB vector similarity search, and LangSmith observability.

## What this validates

The pipeline ingests user session records (commands run, files accessed, bytes transferred, privilege escalations), embeds them into a vector store, and applies machine learning to surface anomalous behavior.

```
S3 (moto) ──► Session Parsing ──► Feature Extraction ──► Isolation Forest
                                                                  │
                                                          Anomaly Results
                                                                  │
                              ChromaDB ◄── Embedding ◄────────────┘
                              (similar session retrieval)
                                                                  │
                                                       LangSmith Tracing
```

## Stack

| Layer | Technology | Purpose |
|---|---|---|
| Ingestion | boto3 + moto | S3 session upload/download (mocked in tests) |
| Parsing | Python dataclasses | Schema validation, timestamp normalization |
| Features | scikit-learn, numpy | 10-dimensional behavioral feature vectors |
| Detection | Isolation Forest | Unsupervised anomaly scoring |
| Embeddings | ChromaDB | Session similarity search |
| Observability | LangSmith | Pipeline trace recording |
| Testing | pytest + pytest-cov | 77 tests, 96% coverage |

## Project structure

```
session-behavior-analysis-qa/
├── src/
│   ├── ingestion/
│   │   ├── s3_client.py        # S3 upload/download/list/delete
│   │   └── session_loader.py   # Schema validation and parsing
│   ├── pipeline/
│   │   ├── feature_extractor.py  # Behavioral feature engineering
│   │   └── anomaly_detector.py   # Isolation Forest wrapper
│   ├── vector_store/
│   │   ├── chroma_client.py    # ChromaDB upsert/query/delete
│   │   └── embedder.py         # Session → natural-language text
│   └── observability/
│       └── tracer.py           # @tracer.trace() decorator + LangSmith
├── tests/
│   ├── conftest.py             # Shared fixtures (moto, ChromaDB, detector)
│   ├── utils.py                # HashEmbeddingFunction (no ONNX needed)
│   ├── test_ingestion.py       # S3 + session parsing (13 tests)
│   ├── test_pipeline.py        # Feature extraction + ML (22 tests)
│   ├── test_vector_store.py    # ChromaDB (13 tests)
│   ├── test_observability.py   # Tracer (12 tests)
│   └── test_integration.py     # End-to-end pipeline (17 tests)
├── data/sample_sessions/
│   ├── normal_sessions.json    # 5 baseline sessions
│   └── anomalous_sessions.json # 5 attack-pattern sessions
├── docs/
│   ├── architecture.md
│   ├── test_plan.md
│   └── test_cases.md
└── pytest.ini
```

## Setup

Requires **Python 3.11+**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in keys for real LangSmith traces:

```bash
cp .env.example .env
```

## Running tests

```bash
# Full suite with coverage
pytest

# Skip integration tests (faster)
pytest -m "not integration"

# Run a single layer
pytest -m ingestion
pytest -m pipeline
pytest -m vector
pytest -m observability
```

## Test results

```
77 passed  ·  0 failed  ·  96% coverage
```

Coverage by module:

| Module | Coverage |
|---|---|
| `pipeline/anomaly_detector.py` | 96% |
| `pipeline/feature_extractor.py` | 100% |
| `vector_store/embedder.py` | 100% |
| `ingestion/s3_client.py` | 95% |
| `ingestion/session_loader.py` | 94% |
| `observability/tracer.py` | 91% |
| `vector_store/chroma_client.py` | 97% |

## Key QA techniques demonstrated

### Testing nondeterministic ML systems

Isolation Forest scores vary with training data and parameters. Tests validate:
- **Output schema** — every result has `session_id`, `is_anomaly` (bool), `anomaly_score` (float)
- **Relative ordering** — anomalous sessions score lower than normal sessions on average
- **High-confidence cases** — extreme outliers must rank below the median of normal sessions
- **Determinism** — same fitted model + same input produces identical output across runs
- **Behavioral sanity** — not all sessions flagged; at least some are flagged in mixed data

### Testing LLM integration points

The summarizer is an injectable callable — in production it calls an LLM; in tests it is a mock:

```python
def mock_summarizer(session, features):
    return json.dumps({
        "session_id": session["session_id"],
        "risk_level": "HIGH",
        "indicators": [...],
    })

results = detector.fit_predict(sessions, summarizer=mock_summarizer)
```

Tests validate output structure: required keys present, `risk_level` in the expected enum, `indicators` is a non-empty list.

### Testing observability

Tracer tests verify that LangSmith emission never blocks the pipeline (failures are swallowed), traces are always recorded locally, and error type and message are captured when the traced function raises.

### S3 testing with moto

All AWS calls use moto's `mock_aws` context manager — no credentials or network required:

```bash
pytest -m ingestion  # all S3 tests run fully offline
```

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `LANGSMITH_API_KEY` | No | Enables real LangSmith trace emission |
| `LANGSMITH_PROJECT` | No | LangSmith project name |
| `OPENAI_API_KEY` | No | Only needed for a real LLM summarizer |
| `AWS_ACCESS_KEY_ID` | No | Set to `testing` for local use (moto handles it) |
| `AWS_SECRET_ACCESS_KEY` | No | Set to `testing` for local use |
| `S3_BUCKET_NAME` | No | Bucket name (default: `session-analysis-data`) |
| `CHROMA_PERSIST_DIR` | No | Path for persistent ChromaDB (omit for in-memory) |

## Docs

- [Architecture](docs/architecture.md) — component design and data flow
- [Test Plan](docs/test_plan.md) — test strategy, scope, risk areas
- [Test Cases](docs/test_cases.md) — full test case reference by layer
