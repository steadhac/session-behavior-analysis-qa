"""
Tests for the S3 ingestion layer and session validation/parsing.
"""

import pytest
from datetime import datetime
from botocore.exceptions import ClientError

from src.ingestion.s3_client import S3SessionClient
from src.ingestion.session_loader import (
    Session,
    SessionValidationError,
    load_sessions,
    parse_session,
    validate_session,
)


# ===========================================================================
# S3 Client
# ===========================================================================

@pytest.mark.ingestion
class TestS3Client:

    def test_upload_download_roundtrip(self, s3_client, normal_sessions):
        key = s3_client.upload_sessions(normal_sessions, "sessions/normal.json")
        downloaded = s3_client.download_sessions(key)
        assert len(downloaded) == len(normal_sessions)
        assert {s["session_id"] for s in downloaded} == {s["session_id"] for s in normal_sessions}

    def test_upload_overwrites_existing_key(self, s3_client, normal_sessions, anomalous_sessions):
        key = "sessions/data.json"
        s3_client.upload_sessions(normal_sessions, key)
        s3_client.upload_sessions(anomalous_sessions, key)
        assert len(s3_client.download_sessions(key)) == len(anomalous_sessions)

    def test_download_nonexistent_key_raises(self, s3_client):
        with pytest.raises(ClientError):
            s3_client.download_sessions("sessions/does_not_exist.json")

    def test_list_and_delete(self, s3_client, normal_sessions):
        s3_client.upload_sessions(normal_sessions, "sessions/a.json")
        s3_client.upload_sessions(normal_sessions, "sessions/b.json")
        keys = s3_client.list_session_keys("sessions/")
        assert {"sessions/a.json", "sessions/b.json"}.issubset(set(keys))

        s3_client.delete_object("sessions/a.json")
        assert "sessions/a.json" not in s3_client.list_session_keys()

    def test_object_metadata(self, s3_client, normal_sessions):
        s3_client.upload_sessions(normal_sessions, "sessions/meta.json")
        meta = s3_client.get_object_metadata("sessions/meta.json")
        assert meta["content_length"] > 0
        assert meta["content_type"] == "application/json"
        assert "last_modified" in meta


# ===========================================================================
# Session Validation
# ===========================================================================

@pytest.mark.ingestion
class TestSessionValidation:

    def test_valid_sessions_pass(self, normal_sessions, anomalous_sessions):
        for s in normal_sessions + anomalous_sessions:
            validate_session(s)  # must not raise

    @pytest.mark.parametrize("bad_patch,match", [
        ({"session_id": None}, "session_id"),          # missing/null id
        ({"session_id": "   "}, "session_id"),         # whitespace-only id
        ({"duration_seconds": -5}, "duration_seconds"),
        ({"bytes_transferred": -1}, "bytes_transferred"),
        ({"commands": "ls -la"}, "commands"),          # string instead of list
    ])
    def test_invalid_session_raises(self, bad_patch, match):
        raw = {
            "session_id": "s-1", "user_id": "u@k.io", "role": "admin",
            "timestamp": "2025-01-01T00:00:00Z",
            "duration_seconds": 60, "commands": [], "files_accessed": [],
            "bytes_transferred": 0, "destination_ip": "10.0.0.1",
            "privilege_escalations": 0, "failed_auth_attempts": 0,
        }
        raw.update(bad_patch)
        with pytest.raises((SessionValidationError, KeyError), match=match):
            validate_session(raw)

    def test_missing_required_field_raises(self):
        with pytest.raises(SessionValidationError):
            validate_session({"user_id": "x@y.io", "role": "admin"})


# ===========================================================================
# Session Parsing
# ===========================================================================

@pytest.mark.ingestion
class TestSessionParsing:

    def test_parse_produces_typed_session(self, minimal_session):
        s = parse_session(minimal_session)
        assert isinstance(s, Session)
        assert isinstance(s.timestamp, datetime)
        assert s.session_id == minimal_session["session_id"]
        assert s.commands == minimal_session["commands"]

    def test_optional_label_defaults_to_none(self):
        raw = {
            "session_id": "lbl-1", "user_id": "u@k.io", "role": "admin",
            "timestamp": "2025-01-01T00:00:00Z",
            "duration_seconds": 60, "commands": [], "files_accessed": [],
            "bytes_transferred": 0, "destination_ip": "10.0.0.1",
            "privilege_escalations": 0, "failed_auth_attempts": 0,
        }
        assert parse_session(raw).label is None


# ===========================================================================
# Batch Loading
# ===========================================================================

@pytest.mark.ingestion
class TestBatchLoading:

    def test_all_valid_sessions_loaded(self, normal_sessions):
        valid, errors = load_sessions(normal_sessions)
        assert len(valid) == len(normal_sessions) and errors == []

    def test_partial_failure_isolates_bad_records(self, normal_sessions, invalid_sessions):
        valid, errors = load_sessions(normal_sessions + invalid_sessions)
        assert len(valid) == len(normal_sessions)
        assert len(errors) == len(invalid_sessions)
        assert all("session_id" in e and "error" in e for e in errors)

    def test_empty_input(self):
        assert load_sessions([]) == ([], [])
