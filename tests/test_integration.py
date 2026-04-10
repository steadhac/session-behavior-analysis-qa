"""
End-to-end integration tests for the full session anomaly detection pipeline.

Flow: S3 (moto) → parse → feature extraction → anomaly detection → ChromaDB indexing
"""

import json
import uuid
import pytest
from moto import mock_aws

from src.ingestion.s3_client import S3SessionClient
from src.ingestion.session_loader import load_sessions
from src.pipeline.anomaly_detector import SessionAnomalyDetector
from src.vector_store.chroma_client import SessionVectorStore
from src.observability.tracer import PipelineTracer
from tests.utils import HashEmbeddingFunction

TEST_BUCKET = "session-analysis-integration"
_EMBED_FN = HashEmbeddingFunction()


def _unique_store() -> SessionVectorStore:
    return SessionVectorStore(
        collection_name=f"intg_{uuid.uuid4().hex}",
        embedding_function=_EMBED_FN,
    )


def run_pipeline(raw_sessions: list, contamination: float = 0.35) -> dict:
    tracer = PipelineTracer(project_name="integration-test")
    tracer._langsmith_enabled = False

    @tracer.trace("session_loading")
    def load(raw):
        return load_sessions(raw)

    @tracer.trace("anomaly_detection", metadata={"contamination": contamination})
    def detect(sessions):
        d = SessionAnomalyDetector(contamination=contamination, random_state=42)
        return d.fit_predict(sessions)

    @tracer.trace("vector_indexing")
    def index(sessions):
        store = _unique_store()
        store.upsert(sessions)
        return store

    valid, errors = load(raw_sessions)
    raw_valid = [s.to_dict() for s in valid]
    results = detect(raw_valid)
    store = index(raw_valid)

    return {"valid": valid, "errors": errors, "results": results, "store": store, "tracer": tracer}


# ===========================================================================
# Full pipeline
# ===========================================================================

@pytest.mark.integration
class TestEndToEndPipeline:

    def test_data_flows_through_all_layers(self, all_sessions):
        out = run_pipeline(all_sessions)
        input_ids = {s["session_id"] for s in all_sessions}

        assert len(out["valid"]) == len(all_sessions)
        assert {s.session_id for s in out["valid"]} == input_ids
        assert {r.session_id for r in out["results"]} == input_ids
        assert out["store"].count() == len(all_sessions)

    def test_all_pipeline_stages_traced_with_no_errors(self, all_sessions):
        out = run_pipeline(all_sessions)
        tracer = out["tracer"]
        for stage in ("session_loading", "anomaly_detection", "vector_indexing"):
            assert len(tracer.get_traces_by_name(stage)) == 1
        assert tracer.summary()["errors"] == 0

    def test_label_metadata_preserved_through_indexing(self, all_sessions, anomalous_sessions):
        out = run_pipeline(all_sessions)
        stored_anomalous_ids = {r["id"] for r in out["store"].get_by_label("anomalous")}
        expected_ids = {s["session_id"] for s in anomalous_sessions}
        assert stored_anomalous_ids == expected_ids

    def test_partial_invalid_sessions_skipped(self, normal_sessions, invalid_sessions):
        out = run_pipeline(normal_sessions + invalid_sessions)
        assert len(out["valid"]) == len(normal_sessions)
        assert len(out["errors"]) == len(invalid_sessions)
        assert len(out["results"]) == len(normal_sessions)
        assert out["store"].count() == len(normal_sessions)


@pytest.mark.integration
class TestS3Ingestion:

    def test_s3_to_pipeline_roundtrip(self, all_sessions):
        with mock_aws():
            client = S3SessionClient(TEST_BUCKET)
            client.ensure_bucket()
            client.upload_sessions(all_sessions, "sessions/batch.json")
            downloaded = client.download_sessions("sessions/batch.json")

        out = run_pipeline(downloaded)
        assert len(out["valid"]) == len(all_sessions)

    def test_multi_batch_merge_from_s3(self, normal_sessions, anomalous_sessions):
        with mock_aws():
            client = S3SessionClient(TEST_BUCKET)
            client.ensure_bucket()
            client.upload_sessions(normal_sessions, "sessions/normal.json")
            client.upload_sessions(anomalous_sessions, "sessions/anomalous.json")
            merged = []
            for key in client.list_session_keys("sessions/"):
                merged.extend(client.download_sessions(key))

        assert len(merged) == len(normal_sessions) + len(anomalous_sessions)


@pytest.mark.integration
class TestLLMSummarizerIntegration:

    def test_mock_summarizer_called_only_for_flagged_sessions(self, all_sessions):
        calls = []

        def mock_llm(session, features):
            calls.append(session["session_id"])
            return f"Risk detected: {features.high_risk_command_count} high-risk commands."

        valid, _ = load_sessions(all_sessions)
        raw = [s.to_dict() for s in valid]
        detector = SessionAnomalyDetector(contamination=0.35, random_state=42)
        results = detector.fit_predict(raw, summarizer=mock_llm)

        flagged_ids = {r.session_id for r in results if r.is_anomaly}
        assert set(calls) == flagged_ids

    def test_structured_summarizer_output_validation(self, all_sessions):
        """
        Validates LLM output schema — the same technique used in production
        to QA nondeterministic AI outputs.
        """
        def structured_llm(session, features):
            return json.dumps({
                "session_id": session["session_id"],
                "risk_level": "HIGH" if features.privilege_escalations > 2 else "MEDIUM",
                "indicators": [
                    f"{features.high_risk_command_count} high-risk commands",
                    f"{features.failed_auth_attempts} failed auth attempts",
                ],
                "recommended_action": "Escalate to SOC",
            })

        valid, _ = load_sessions(all_sessions)
        raw = [s.to_dict() for s in valid]
        detector = SessionAnomalyDetector(contamination=0.35, random_state=42)
        results = detector.fit_predict(raw, summarizer=structured_llm)

        for r in results:
            if not r.is_anomaly:
                continue
            parsed = json.loads(r.summary)
            assert parsed["session_id"] == r.session_id
            assert parsed["risk_level"] in ("HIGH", "MEDIUM", "LOW")
            assert isinstance(parsed["indicators"], list) and len(parsed["indicators"]) > 0
            assert "recommended_action" in parsed
