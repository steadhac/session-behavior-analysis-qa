# Test Plan — Session Behavior Analysis QA Framework

**Version:** 1.1  
**System under test:** Session Anomaly Detection Pipeline + Drift & Bias Detection  
**Test framework:** pytest 8.3.4, Python 3.11

---

## 1. Objectives

1. Validate that every layer of the pipeline handles both valid and invalid inputs correctly.
2. Verify that the Isolation Forest anomaly detector surfaces the right *relative* signals — anomalous sessions rank worse than normal sessions — without asserting exact score values that would make tests brittle across model versions.
3. Confirm that LLM integration points (the summarizer callable) are testable in isolation using mocks, and that their output can be validated structurally.
4. Ensure that observability (LangSmith tracing) never blocks pipeline execution, even when the telemetry backend is unavailable.
5. Demonstrate end-to-end data fidelity: session IDs, labels, and feature values are preserved consistently through ingestion → detection → vector indexing.
6. Validate drift detection: confirm that KS-test-based monitoring reliably surfaces distribution shifts in production session features while suppressing false alarms on stable data.
7. Validate bias detection: confirm that disparate impact analysis correctly identifies when the model flags user groups at disproportionate rates, and that labeled evaluation (FPR/FNR) produces numerically correct per-group metrics.

---

## 2. Scope

### In scope

| Area | What is tested |
|---|---|
| S3 ingestion | Upload, download, listing, deletion, metadata, moto isolation |
| Session parsing | Schema validation, timestamp normalization, batch loading with partial failures |
| Feature extraction | 10-dimensional vector derivation, high-risk command classification, sensitive file detection |
| Anomaly detection | Model lifecycle (fit/predict/fit_predict), output schema, behavioral correctness, summarizer injection |
| Vector store | Upsert idempotency, cosine similarity search, label filtering, deletion |
| Embedder | Text conversion correctness, handling of empty/null fields |
| Observability tracer | Decorator behavior, duration measurement, error capture, LangSmith gating |
| Integration | Full pipeline flow from S3 → parse → detect → index; partial-failure handling; mock LLM validation |
| Drift detection | Lifecycle (fit/compare/fit_compare), report schema, KS statistical behavior, threshold sensitivity |
| Bias detection | Lifecycle, disparate impact formula, labeled FPR/FNR, threshold comparison, edge cases |

### Out of scope

- Training or fine-tuning ML models
- Real AWS S3, real ChromaDB server, or real LangSmith API calls
- UI or API endpoint testing
- Performance/load testing
- Security penetration testing

---

## 3. Test approach by system type

### 3.1 Deterministic components (ingestion, parsing, feature extraction, tracer)

Standard unit testing: assert exact output values, exact error messages, exact field presence. These components have no randomness and can be tested with typical `assert x == y` patterns.

### 3.2 Nondeterministic ML components (Isolation Forest)

Isolation Forest scores vary with training data composition, `contamination` parameter, and sklearn version. Tests use the following techniques:

**Schema validation** — assert output structure, not values:
```python
assert isinstance(r.is_anomaly, bool)
assert isinstance(r.anomaly_score, float)
```

**Relative ordering** — assert the direction of scoring, not exact scores:
```python
avg_anomalous_score = mean([r.anomaly_score for r in anomalous_results])
avg_normal_score = mean([r.anomaly_score for r in normal_results])
assert avg_anomalous_score < avg_normal_score
```

**High-confidence cases** — assert that extreme outliers always rank below normal median:
```python
assert high_risk_result.anomaly_score < median(normal_scores)
```

**Determinism** — same fitted model + same inputs must produce identical outputs:
```python
results_a = detector.predict(sessions)
results_b = detector.predict(sessions)
assert all(a.anomaly_score == approx(b.anomaly_score) for a, b in zip(results_a, results_b))
```

**Sanity bounds** — assert the model is not trivially broken:
```python
assert 0 < len([r for r in results if r.is_anomaly]) < len(results)
```

### 3.3 LLM integration points (summarizer)

The summarizer is an injectable callable, making it fully mockable in tests. Tests validate:

- **Call gating**: the summarizer is invoked exactly for flagged sessions, not normal ones
- **Output schema**: mock returns structured JSON; tests parse and validate required keys
- **Enum validation**: `risk_level` is in `{"HIGH", "MEDIUM", "LOW"}`
- **Non-empty content**: `indicators` list is present and non-empty

### 3.5 Drift detection testing strategy

Drift detection uses a statistical test (KS), so tests must verify *statistical behavior* rather than exact numeric outputs. The approach:

**Known-shift injection** — synthetic sessions are generated with numpy `RandomState` seeds. Normal sessions have `duration_seconds` 60–600s and `bytes_transferred` 1K–20K. Drifted sessions have 10x higher bytes and 5x longer duration. With 50+ samples per group, these shifts produce reliable KS detections without flakiness.

**False-alarm suppression** — two draws from the same distribution (same generator, different seeds) should not be flagged at `drift_threshold=0.3`. This is verified with 50 samples per side.

**Threshold sensitivity** — a stricter `drift_threshold` (e.g., 0.1) should flag the dataset drifted sooner than a lenient one (0.9) on the same mild-variation data.

**Schema invariants** — regardless of whether drift is detected, the report structure (all keys, all types, value ranges) must be valid.

### 3.6 Bias detection testing strategy

Bias detection is deterministic given hand-crafted predictions, so tests can assert exact computed values.

**Hand-crafted group compositions** — sessions and predictions are constructed inline with known flag counts (e.g., 1/10 flagged for admin, 9/10 for read_only). The expected disparate impact ratio is computed by inspection and asserted with `pytest.approx`.

**Labeled FPR/FNR** — ground truth labels are assigned such that FPR for each group can be verified arithmetically (e.g., 2 of 5 normals flagged → FPR = 0.4).

**Edge cases** — all flagged (ratio = 1.0, no bias), none flagged (max_rate = 0, defaults to 1.0), three groups (global min/max across all groups).

### 3.7 External service mocking

| Service | Mock strategy |
|---|---|
| AWS S3 | moto `mock_aws` context manager per test |
| ChromaDB embeddings | `HashEmbeddingFunction` (deterministic, no ONNX) |
| LangSmith | `tracer._langsmith_enabled = False`; `patch.object` for gating tests |
| LLM summarizer | Inline mock function passed to `predict()` |

---

## 3.5 Mocking strategy and bugs targeted

The core principle is **mock at the boundary, test the logic**. Every mock sits at a boundary between the system and something outside it — a cloud service, a hardware-dependent runtime, or a nondeterministic external API. Mocking at those boundaries means the production code paths (parsing, feature math, model training, ChromaDB queries) run for real in every test.

| Component | Mocked? | How | Why | Bugs targeted |
|---|---|---|---|---|
| **AWS S3** | Yes — always | `moto mock_aws` context manager | No credentials, no network, no cost. moto intercepts boto3 at the library level so production code runs unchanged. | Wrong S3 key construction, missing bucket creation, incorrect content-type headers, pagination bugs in `list_session_keys`, silent data corruption on upload/download roundtrip |
| **ChromaDB embedding model** (ONNX) | Yes — in tests | `HashEmbeddingFunction` (SHA-256 → float array) | The default model requires a 79MB ONNX download and CoreML/GPU inference, which fails in CI. The hash function is deterministic and produces the same vector dimensionality (384). | Broken upsert/delete/query API calls, incorrect metadata storage, collection state leaking between tests, wrong n_results capping logic |
| **LangSmith** | Yes — always | `tracer._langsmith_enabled = False`; `patch.object` for gating tests | Tests must run offline. The local trace buffer is always populated regardless of network. | Tracer that blocks the pipeline on network failure, missing error capture, duration not recorded when function raises, LangSmith called when API key is absent |
| **LLM summarizer** | Yes — always | Inline mock function injected into `predict()` | The summarizer is an injectable callable by design. Allows testing call gating, output schema, and determinism without LLM latency or cost. | Summarizer called for normal sessions (wasted cost), skipped for flagged sessions (missing alerts), output missing required keys, `risk_level` outside expected enum, `summary` not attached to result |
| **ChromaDB storage** | Partial — ephemeral | `EphemeralClient` with UUID collection names | No filesystem state between tests, but real ChromaDB query and upsert code paths run. UUID names prevent state leaking across tests. | Upsert not idempotent, label metadata stored incorrectly, deleted sessions still returned by filters, count mismatch after batch operations |
| **Isolation Forest** | Not mocked | Real `sklearn.IsolationForest`, seeded | The model is the thing under test. Mocking it would only confirm our mock behaves like sklearn — not that our features and thresholds work. | Features that don't separate anomalies from normal traffic, contamination threshold misconfigured, numpy bool leaking as `is_anomaly`, non-determinism in predict path, model used before fit |
| **Feature extractor** | Not mocked | Pure Python functions | No I/O, no randomness, fully deterministic. Mocking it would hide bugs in the exact thing being verified. | Risk commands classified as safe (or vice versa), divide-by-zero on zero-duration sessions, `None` fields crashing instead of defaulting, unique command count not deduplicating, sensitive path matching too narrow or broad |
| **Session parsing / validation** | Not mocked | Direct function calls | Pure logic with no external dependencies. Tests assert on exact output values and error messages. | Missing field not caught at ingestion, negative numeric values accepted, `commands` as string silently miscounted, timestamp parsing failing on `Z`-suffix ISO 8601, one bad record killing an entire batch |
| **Sample session data** | Not mocked | Real JSON files on disk | The data is part of the test specification. Using real files catches serialization issues and exercises the full data contract. | JSON schema drift between files and the `Session` dataclass, field name typos, encoding issues on read, missing `label` field breaking label-filter tests downstream |

---

## 4. Test layers and markers

| Marker | File | Count | Description |
|---|---|---|---|
| `ingestion` | `test_ingestion.py` | 13 | S3 operations + session parsing |
| `pipeline` | `test_pipeline.py` | 22 | Feature extraction + anomaly detection |
| `vector` | `test_vector_store.py` | 13 | ChromaDB operations |
| `observability` | `test_observability.py` | 12 | PipelineTracer |
| `integration` | `test_integration.py` | 17 | Full end-to-end flow |
| `drift` | `test_drift.py` | 17 | Statistical drift detection (KS test) |
| `bias` | `test_bias.py` | 12 | Fairness / disparate impact analysis |

**Total: 106 tests · 95% coverage**

Run subsets:
```bash
pytest -m ingestion            # fast, no ML involved
pytest -m "drift or bias"      # ML quality / fairness checks only
pytest -m "not integration"    # skip slower end-to-end tests
pytest -m integration          # only integration tests
```

---

## 5. Test data

### Normal sessions (`data/sample_sessions/normal_sessions.json`)

Five sessions representing legitimate activity:
- `sess-001`: Admin checking logs and service status
- `sess-002`: Engineer doing git/docker/kubectl operations
- `sess-003`: Read-only analyst checking system resources
- `sess-004`: SRE tailing application logs
- `sess-005`: Admin onboarding a new staff member (privilege escalation = 1, expected)

### Anomalous sessions (`data/sample_sessions/anomalous_sessions.json`)

Five sessions representing attacker TTPs:
- `anom-001`: C2 reverse shell (wget, nc, chmod, shadow file access)
- `anom-002`: Destructive disk operations and log wiping (dd, mkfs, rm -rf)
- `anom-003`: Network reconnaissance and data exfiltration (nmap, scp, rsync)
- `anom-004`: Backdoor account creation (useradd uid=0, sudoers modification)
- `anom-005`: Credential exfiltration via curl to external host

### Edge-case fixtures (inline in `conftest.py`)

- `minimal_session`: Single-command, zero-risk session
- `high_risk_session`: Extreme outlier — 7 high-risk commands, 5 privilege escalations, 50MB transferred
- `invalid_sessions`: Three records with schema violations (missing field, negative duration, commands as string)

---

## 6. Test environment

| Requirement | Value |
|---|---|
| Python | 3.11+ |
| pytest | 8.3.4 |
| AWS credentials | Not required (moto) |
| LangSmith API key | Not required (disabled in tests) |
| OpenAI API key | Not required (summarizer mocked) |
| Network access | Not required |
| ChromaDB ONNX model | Not required (HashEmbeddingFunction) |

---

## 7. Risk areas

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Isolation Forest score ordering breaks with new sklearn version | Medium | Medium | Tests assert relative ordering, not exact values; contamination param is explicit |
| ChromaDB API changes between versions | Medium | High | Pinned to 0.6.3 in requirements; operations wrapped in thin adapter |
| LangSmith client API changes | Low | Low | Emission is best-effort and swallowed; local traces are always the source of truth |
| moto S3 API drift from real AWS | Low | Medium | moto is pinned (5.0.28); tests cover only the operations used in production code |
| ONNX/CoreML compatibility | High (on Mac) | High in CI | Replaced entirely by HashEmbeddingFunction in tests |

---

## 8. Entry and exit criteria

### Entry criteria
- All dependencies installed (`pip install -r requirements.txt`)
- Python 3.11+ available

### Exit criteria
- All 106 tests pass
- Coverage ≥ 90% across `src/`
- No test depends on external network, credentials, or local file state outside the repo

---

## 9. Defect classification

| Severity | Criteria | Example |
|---|---|---|
| P1 — Critical | Pipeline produces incorrect anomaly classifications for known attack patterns | Backdoor creation session not flagged |
| P2 — High | Data loss or corruption between pipeline layers | session_id changed after parsing |
| P3 — Medium | Edge-case input not handled gracefully | Null `commands` field crashes feature extractor |
| P4 — Low | Observability gap | LangSmith event missing a metadata field |
