"""
Session-to-text conversion for vector embedding.

ChromaDB uses its own default embedding function (all-MiniLM-L6-v2 via
sentence-transformers). We convert structured session dicts to descriptive
natural-language strings so that semantically similar sessions cluster
together in vector space — enabling "find sessions similar to this anomaly"
queries during threat investigation.
"""


def session_to_text(session: dict) -> str:
    """
    Convert a session dict to a natural-language string for embedding.

    The string is designed to surface behaviorally meaningful signals:
    commands run, files accessed, privilege use, and data volume.
    """
    commands = session.get("commands") or []
    files = session.get("files_accessed") or []
    role = session.get("role", "unknown")
    user = session.get("user_id", "unknown")
    duration = session.get("duration_seconds", 0)
    transferred = session.get("bytes_transferred", 0)
    priv_esc = session.get("privilege_escalations", 0)
    failed_auth = session.get("failed_auth_attempts", 0)
    label = session.get("label", "")

    cmd_str = ", ".join(commands) if commands else "none"
    file_str = ", ".join(files) if files else "none"

    parts = [
        f"User {user} with role {role} established a session lasting {duration} seconds.",
        f"Commands executed: {cmd_str}.",
        f"Files accessed: {file_str}.",
        f"Bytes transferred: {transferred}.",
        f"Privilege escalations: {priv_esc}.",
        f"Failed authentication attempts: {failed_auth}.",
    ]
    if label:
        parts.append(f"Classification: {label}.")

    return " ".join(parts)
