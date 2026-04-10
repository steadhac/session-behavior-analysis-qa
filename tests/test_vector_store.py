"""
Tests for the ChromaDB vector store layer: embedder, upsert, query, and deletion.
"""

import pytest

from src.vector_store.embedder import session_to_text
from src.vector_store.chroma_client import SessionVectorStore


# ===========================================================================
# Embedder
# ===========================================================================

@pytest.mark.vector
class TestSessionEmbedder:

    def test_text_contains_key_session_fields(self, minimal_session):
        text = session_to_text(minimal_session)
        assert minimal_session["user_id"] in text
        assert minimal_session["role"] in text
        for cmd in minimal_session["commands"]:
            assert cmd in text

    def test_different_sessions_produce_different_text(self, minimal_session, high_risk_session):
        assert session_to_text(minimal_session) != session_to_text(high_risk_session)

    def test_empty_commands_handled_gracefully(self):
        session = {"session_id": "e", "user_id": "u@k.io", "role": "read_only",
                   "commands": [], "files_accessed": [], "duration_seconds": 30,
                   "bytes_transferred": 0, "privilege_escalations": 0, "failed_auth_attempts": 0}
        assert "none" in session_to_text(session).lower()


# ===========================================================================
# Upsert, Count, and Idempotency
# ===========================================================================

@pytest.mark.vector
class TestVectorStoreUpsert:

    def test_upsert_and_count(self, vector_store, normal_sessions):
        assert vector_store.count() == 0
        n = vector_store.upsert(normal_sessions)
        assert n == len(normal_sessions)
        assert vector_store.count() == len(normal_sessions)

    def test_upsert_is_idempotent(self, vector_store, normal_sessions):
        vector_store.upsert(normal_sessions)
        vector_store.upsert(normal_sessions)
        assert vector_store.count() == len(normal_sessions)

    def test_upsert_empty_is_noop(self, vector_store):
        assert vector_store.upsert([]) == 0
        assert vector_store.count() == 0

    def test_labels_stored_as_metadata(self, vector_store, normal_sessions, anomalous_sessions):
        vector_store.upsert(normal_sessions + anomalous_sessions)
        normal = vector_store.get_by_label("normal")
        anomalous = vector_store.get_by_label("anomalous")
        assert len(normal) == len(normal_sessions)
        assert len(anomalous) == len(anomalous_sessions)
        assert all(r["metadata"]["label"] == "normal" for r in normal)
        assert all(r["metadata"]["label"] == "anomalous" for r in anomalous)


# ===========================================================================
# Similarity Query
# ===========================================================================

@pytest.mark.vector
class TestSimilarityQuery:

    def test_query_empty_store_returns_empty(self, vector_store, minimal_session):
        assert vector_store.query_similar(minimal_session) == []

    def test_query_structure_and_n_results(self, populated_vector_store, minimal_session):
        results = populated_vector_store.query_similar(minimal_session, n_results=3)
        assert len(results) <= 3
        for r in results:
            assert {"id", "distance", "metadata"}.issubset(r)
            assert r["distance"] >= -1e-5  # allow float epsilon

    def test_session_finds_itself_as_top_neighbor(self, vector_store, normal_sessions):
        vector_store.upsert(normal_sessions)
        results = vector_store.query_similar(normal_sessions[0], n_results=3)
        assert normal_sessions[0]["session_id"] in [r["id"] for r in results]


# ===========================================================================
# Deletion and ID Lookup
# ===========================================================================

@pytest.mark.vector
class TestDeletionAndLookup:

    def test_delete_removes_sessions(self, vector_store, normal_sessions):
        vector_store.upsert(normal_sessions)
        target = normal_sessions[0]["session_id"]
        vector_store.delete([target])
        assert vector_store.count() == len(normal_sessions) - 1
        assert target not in [r["id"] for r in vector_store.get_by_label("normal")]

    def test_delete_empty_list_is_noop(self, vector_store, normal_sessions):
        vector_store.upsert(normal_sessions)
        vector_store.delete([])
        assert vector_store.count() == len(normal_sessions)

    def test_get_by_ids_returns_document_and_metadata(self, vector_store, normal_sessions):
        vector_store.upsert(normal_sessions)
        target_id = normal_sessions[0]["session_id"]
        results = vector_store.get_by_ids([target_id])
        assert len(results) == 1
        assert results[0]["id"] == target_id
        assert "document" in results[0] and "metadata" in results[0]
