"""Parsing and validation for session records ingested from S3."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

REQUIRED_FIELDS = frozenset({
    "session_id",
    "user_id",
    "role",
    "timestamp",
    "duration_seconds",
    "commands",
    "files_accessed",
    "bytes_transferred",
    "destination_ip",
    "privilege_escalations",
    "failed_auth_attempts",
})

VALID_ROLES = frozenset({"admin", "engineer", "read_only", "analyst", "operator"})


class SessionValidationError(ValueError):
    """Raised when a session record fails schema or value validation."""


@dataclass
class Session:
    session_id: str
    user_id: str
    role: str
    timestamp: datetime
    duration_seconds: int
    commands: list
    files_accessed: list
    bytes_transferred: int
    destination_ip: str
    privilege_escalations: int
    failed_auth_attempts: int
    label: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "role": self.role,
            "timestamp": self.timestamp.isoformat(),
            "duration_seconds": self.duration_seconds,
            "commands": self.commands,
            "files_accessed": self.files_accessed,
            "bytes_transferred": self.bytes_transferred,
            "destination_ip": self.destination_ip,
            "privilege_escalations": self.privilege_escalations,
            "failed_auth_attempts": self.failed_auth_attempts,
            "label": self.label,
        }


def validate_session(raw: dict) -> None:
    """Raise SessionValidationError if the raw dict violates schema constraints."""
    missing = REQUIRED_FIELDS - set(raw.keys())
    if missing:
        raise SessionValidationError(f"Missing required fields: {sorted(missing)}")

    if not isinstance(raw["session_id"], str) or not raw["session_id"].strip():
        raise SessionValidationError("session_id must be a non-empty string")

    if not isinstance(raw["commands"], list):
        raise SessionValidationError("commands must be a list")

    if not isinstance(raw["files_accessed"], list):
        raise SessionValidationError("files_accessed must be a list")

    for field in ("duration_seconds", "bytes_transferred", "privilege_escalations", "failed_auth_attempts"):
        if not isinstance(raw[field], (int, float)):
            raise SessionValidationError(f"{field} must be numeric")
        if raw[field] < 0:
            raise SessionValidationError(f"{field} cannot be negative")

    if not isinstance(raw["destination_ip"], str):
        raise SessionValidationError("destination_ip must be a string")


def parse_session(raw: dict) -> Session:
    """Validate and parse a raw session dict into a typed Session object."""
    validate_session(raw)
    ts_str = raw["timestamp"].replace("Z", "+00:00")
    return Session(
        session_id=raw["session_id"],
        user_id=raw["user_id"],
        role=raw["role"],
        timestamp=datetime.fromisoformat(ts_str),
        duration_seconds=int(raw["duration_seconds"]),
        commands=list(raw["commands"]),
        files_accessed=list(raw["files_accessed"]),
        bytes_transferred=int(raw["bytes_transferred"]),
        destination_ip=raw["destination_ip"],
        privilege_escalations=int(raw["privilege_escalations"]),
        failed_auth_attempts=int(raw["failed_auth_attempts"]),
        label=raw.get("label"),
    )


def load_sessions(raw_sessions: list) -> tuple:
    """
    Parse a list of raw session dicts.

    Returns:
        (valid_sessions, parse_errors) where valid_sessions is a list of Session
        objects and parse_errors is a list of dicts describing failures.
    """
    valid, errors = [], []
    for raw in raw_sessions:
        try:
            valid.append(parse_session(raw))
        except (SessionValidationError, ValueError, KeyError, TypeError) as exc:
            errors.append({
                "session_id": raw.get("session_id", "unknown"),
                "error": str(exc),
            })
    return valid, errors
