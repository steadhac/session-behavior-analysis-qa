# Architecture

## Overview

The session behavior analysis pipeline processes raw session data through four layers: ingestion, feature extraction, anomaly detection, and vector-based similarity search. A cross-cutting observability layer traces every operation to LangSmith.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        External Sources                             │
│          Session recordings / audit logs / access events           │
└─────────────────────┬───────────────────────────────────────────────┘
                      │  Raw JSON session records
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Ingestion Layer                                 │
│                                                                     │
│   S3SessionClient (boto3)                                           │
│   ├── upload_sessions()   → PUT object to S3 bucket                │
│   ├── download_sessions() → GET and deserialize JSON               │
│   └── list_session_keys() → paginated prefix listing               │
│                                                                     │
│   SessionLoader                                                     │
│   ├── validate_session()  → schema + value bounds check            │
│   ├── parse_session()     → typed Session dataclass                │
│   └── load_sessions()     → batch parse, collect errors separately │
└─────────────────────┬───────────────────────────────────────────────┘
                      │  List[Session]
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Pipeline Layer                                  │
│                                                                     │
│   FeatureExtractor                                                  │
│   ├── Extracts 10 numeric features per session                     │
│   ├── High-risk command detection (MITRE ATT&CK TTPs)              │
│   ├── Sensitive file path detection                                 │
│   └── Behavioral ratios (bytes/sec, risk ratio, unique cmds)       │
│                                                                     │
│   SessionAnomalyDetector (Isolation Forest)                        │
│   ├── fit()         → train on baseline sessions                   │
│   ├── predict()     → score + flag + optionally summarize          │
│   └── fit_predict() → train-and-score in one call                  │
│                                                                     │
│   Optional LLM Summarizer (injected callable)                      │
│   └── Called only for flagged sessions; returns structured text    │
└──────────────┬──────────────────────────┬───────────────────────────┘
               │  AnomalyDetectionResult  │  SessionFeatures
               ▼                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     Vector Store Layer                              │
│                                                                     │
│   SessionEmbedder                                                   │
│   └── session_to_text() → natural-language session description     │
│                                                                     │
│   SessionVectorStore (ChromaDB)                                    │
│   ├── upsert()          → embed + store (idempotent by session_id) │
│   ├── query_similar()   → cosine similarity search                 │
│   ├── get_by_label()    → metadata-filtered retrieval              │
│   ├── get_by_ids()      → direct ID lookup                         │
│   └── delete()          → remove sessions from index              │
└─────────────────────────────────────────────────────────────────────┘

                        ↕  all layers
┌─────────────────────────────────────────────────────────────────────┐
│                     Observability Layer                             │
│                                                                     │
│   PipelineTracer                                                    │
│   ├── @tracer.trace(name, metadata) decorator                      │
│   ├── Records TraceEvent (name, inputs, outputs, error, duration)  │
│   ├── Local trace buffer (always available, no network required)   │
│   └── Best-effort LangSmith emission (failure is silently swallowed)│
└─────────────────────────────────────────────────────────────────────┘

          ↕  runs offline against reference + production windows
┌─────────────────────────────────────────────────────────────────────┐
│                     Drift Detection Layer                           │
│                                                                     │
│   DriftDetector                                                     │
│   ├── fit(reference_sessions)   → store baseline feature matrix    │
│   ├── compare(current_sessions) → KS test per feature              │
│   ├── fit_compare()             → convenience one-shot method      │
│   └── DriftReport                                                  │
│       ├── FeatureDriftResult[]  → ks_statistic, p_value, drifted  │
│       ├── drift_score           → fraction of features drifted     │
│       └── dataset_drifted       → True if score > drift_threshold  │
└─────────────────────────────────────────────────────────────────────┘

          ↕  runs against model predictions + group attribute
┌─────────────────────────────────────────────────────────────────────┐
│                     Bias Detection Layer                            │
│                                                                     │
│   BiasDetector                                                      │
│   ├── evaluate(sessions, predictions, [ground_truth_labels])       │
│   ├── evaluate_multiple(..., attributes=[...])  → batch eval       │
│   └── BiasReport                                                   │
│       ├── GroupMetrics[]  → flag_rate, FPR, FNR per group value    │
│       ├── disparate_impact_ratio  → min_rate / max_rate            │
│       ├── flag_rate_parity_gap    → max_rate - min_rate            │
│       └── biased  → True if disparate_impact_ratio < 0.8           │
└─────────────────────────────────────────────────────────────────────┘
```

## Component details

### Ingestion Layer

**`S3SessionClient`** wraps boto3 for session data storage. Records are stored as JSON arrays under configurable S3 prefixes (e.g., `sessions/2025-03/batch_01.json`). In tests, moto's `mock_aws` context manager intercepts all boto3 calls — no AWS credentials or network required.

**`SessionLoader`** enforces the session schema before any data enters the pipeline. Validation checks:
- All required fields present
- `commands` and `files_accessed` are lists (not strings)
- Numeric fields (`duration_seconds`, `bytes_transferred`, etc.) are non-negative
- `session_id` is a non-empty string

`load_sessions()` uses a partial-failure model: invalid records are collected into an error list rather than raising, so one bad record doesn't discard an entire batch.

### Pipeline Layer

**Feature extraction** converts structured session dicts into 10-dimensional float vectors:

| Feature | Description |
|---|---|
| `duration_seconds` | Session length |
| `command_count` | Total commands executed |
| `high_risk_command_count` | Commands in the MITRE ATT&CK-aligned risk set |
| `high_risk_command_ratio` | Risk commands / total commands |
| `sensitive_file_count` | Files accessed from sensitive paths (`/etc/shadow`, `/.ssh/`, etc.) |
| `bytes_transferred` | Total bytes moved |
| `bytes_per_second` | Transfer rate (exfiltration signal) |
| `privilege_escalations` | Count of escalation events |
| `failed_auth_attempts` | Failed authentication events |
| `unique_command_count` | Number of distinct command executables used |

**`SessionAnomalyDetector`** wraps `sklearn.ensemble.IsolationForest`. Design choices relevant to QA:
- `fit()` and `predict()` are separated so a fitted model can be reused across multiple prediction batches, enabling regression testing against a stable baseline
- `contamination` is configurable (default 10%) to tune the flagging threshold
- The `summarizer` argument is an injectable callable — in production this would be an LLM call; in tests it is a mock, keeping tests fast and deterministic

### Vector Store Layer

**`SessionEmbedder`** converts session dicts to descriptive natural-language strings. ChromaDB converts these to dense vectors for cosine similarity search. In tests, a `HashEmbeddingFunction` replaces the default ONNX model to avoid hardware-specific inference dependencies in CI.

**`SessionVectorStore`** supports label-based metadata filtering, enabling investigative queries like "find all anomalous sessions from this role."

### Observability Layer

**`PipelineTracer`** uses a decorator pattern (`@tracer.trace(name, metadata)`) consistent with LangChain's `@traceable`. Every traced call records operation name, input argument counts, output type, error type and message on failure, and wall-clock duration. LangSmith emission is gated on `LANGSMITH_API_KEY` being set, and any emission failure is swallowed — observability must never block the pipeline.

### Drift Detection Layer

**`DriftDetector`** monitors whether the statistical properties of production session data have shifted relative to the baseline on which the anomaly model was trained. It uses the **Kolmogorov-Smirnov two-sample test** per feature — a nonparametric test that is sensitive to shifts in mean, variance, and distribution shape without assuming normality.

Workflow:
1. `fit(reference_sessions)` — extract the 10-feature matrix from training/baseline sessions and store it.
2. `compare(current_sessions)` — extract the same features from production sessions, run a KS test for each feature, and return a `DriftReport`.

If more than `drift_threshold` (default 30%) of features drift, `dataset_drifted = True` — a signal that model retraining is recommended.

**`DriftReport`** exposes:
- Per-feature results: KS statistic (0–1), p-value, drifted flag, reference/current mean and std
- `drift_score`: fraction of features with p < 0.05
- `mean_shift` property on each result: `|current_mean − reference_mean|`

### Bias Detection Layer

**`BiasDetector`** measures whether the anomaly detection model flags different user groups at disproportionate rates. This addresses a common ML fairness failure mode: the model learns artifacts in training data that cause it to over-flag one role (e.g., `read_only`) relative to another (`admin`), independent of actual behavioral differences.

Two evaluation modes:

**Unlabeled** — requires only model predictions and session group attributes:
- Flag rate per group (fraction of sessions flagged as anomalous)
- Disparate impact ratio: `min(flag_rate) / max(flag_rate)` — below **0.8** (the four-fifths rule) signals bias

**Labeled** — additionally requires ground truth labels (`"normal"` / `"anomalous"`):
- False positive rate per group: how often normal sessions are incorrectly flagged
- False negative rate per group: how often anomalous sessions are missed

`evaluate_multiple()` runs evaluation across several group attributes (e.g., `role`, `department`) in a single call.

## Data model

### Session record (raw JSON)

```json
{
  "session_id": "sess-001",
  "user_id": "admin@corp.io",
  "role": "admin",
  "timestamp": "2025-03-01T09:02:11Z",
  "duration_seconds": 312,
  "commands": ["ls /var/log", "cat /etc/passwd", "systemctl status sshd"],
  "files_accessed": ["/var/log/auth.log"],
  "bytes_transferred": 4096,
  "destination_ip": "10.0.1.5",
  "privilege_escalations": 0,
  "failed_auth_attempts": 0,
  "label": "normal"
}
```

### AnomalyDetectionResult

```python
@dataclass
class AnomalyDetectionResult:
    session_id: str
    is_anomaly: bool           # True if Isolation Forest flagged this session
    anomaly_score: float       # score_samples() output; more negative = more anomalous
    features: SessionFeatures  # the 10-dimensional feature vector
    summary: Optional[str]     # LLM-generated summary (only for flagged sessions)
```

## Testing environment isolation

| Resource | Isolation mechanism |
|---|---|
| S3 | moto `mock_aws` context manager per test |
| ChromaDB | New `EphemeralClient` with UUID collection name per fixture call |
| Isolation Forest | Fresh `SessionAnomalyDetector` instance per test |
| LangSmith | `_langsmith_enabled = False` in all test fixtures |
| ONNX embeddings | Replaced with deterministic `HashEmbeddingFunction` |
