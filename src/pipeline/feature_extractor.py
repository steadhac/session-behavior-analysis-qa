"""
Feature extraction for session records.

Converts raw session dicts into numeric feature vectors suitable for
Isolation Forest anomaly detection. Features are designed around common
threat indicators: privilege escalation, lateral movement, data exfiltration,
and credential access.
"""

import numpy as np
from dataclasses import dataclass

# Shell commands commonly associated with attacker TTPs (MITRE ATT&CK)
HIGH_RISK_COMMANDS = frozenset({
    # Exfiltration / C2
    "wget", "curl", "nc", "netcat", "ncat", "socat",
    # Reconnaissance
    "nmap", "masscan", "ping", "traceroute", "dig", "host", "whois",
    # Privilege escalation
    "su", "sudo", "pkexec",
    # Persistence
    "crontab", "at", "systemctl", "service", "chkconfig",
    # Credential access
    "passwd", "useradd", "adduser", "usermod", "groupadd", "chpasswd",
    # Lateral movement
    "ssh", "sftp", "scp", "rsync", "rsh",
    # Defense evasion
    "chmod", "chown", "chattr", "history",
    # Disk operations (destructive or staging)
    "dd", "mkfs", "fdisk", "gdisk", "shred",
    # Network config changes
    "iptables", "nft", "ufw", "firewall-cmd",
})

# File paths that should not be accessed outside of specific admin workflows
SENSITIVE_PATHS = frozenset({
    "/etc/passwd",
    "/etc/shadow",
    "/etc/sudoers",
    "/etc/group",
    "/etc/hosts",
    "/etc/crontab",
    "/etc/ssh/",
    "/root/",
    "/.ssh/",
    "/proc/net/",
    "/var/log/auth",
    "/var/log/secure",
})


@dataclass
class SessionFeatures:
    """Numeric feature vector derived from a single session record."""

    session_id: str
    duration_seconds: float
    command_count: int
    high_risk_command_count: int
    high_risk_command_ratio: float
    sensitive_file_count: int
    bytes_transferred: float
    bytes_per_second: float
    privilege_escalations: int
    failed_auth_attempts: int
    unique_command_count: int

    def to_array(self) -> np.ndarray:
        """Return feature values as a float array for ML model consumption."""
        return np.array([
            self.duration_seconds,
            self.command_count,
            self.high_risk_command_count,
            self.high_risk_command_ratio,
            self.sensitive_file_count,
            self.bytes_transferred,
            self.bytes_per_second,
            self.privilege_escalations,
            self.failed_auth_attempts,
            self.unique_command_count,
        ], dtype=float)

    @staticmethod
    def feature_names() -> list:
        return [
            "duration_seconds",
            "command_count",
            "high_risk_command_count",
            "high_risk_command_ratio",
            "sensitive_file_count",
            "bytes_transferred",
            "bytes_per_second",
            "privilege_escalations",
            "failed_auth_attempts",
            "unique_command_count",
        ]


def _command_base(cmd: str) -> str:
    """Return the base executable name from a shell command string."""
    return cmd.strip().split()[0].lower() if cmd.strip() else ""


def _is_high_risk_command(cmd: str) -> bool:
    return _command_base(cmd) in HIGH_RISK_COMMANDS


def _is_sensitive_file(path: str) -> bool:
    return any(path.startswith(s) or s in path for s in SENSITIVE_PATHS)


def extract_features(session: dict) -> SessionFeatures:
    """
    Derive a SessionFeatures object from a raw session dict.

    Safe to call on partially populated dicts — missing numeric fields
    default to 0 and missing lists default to empty.
    """
    commands = session.get("commands") or []
    files = session.get("files_accessed") or []
    duration = max(float(session.get("duration_seconds", 1) or 1), 1.0)
    transferred = float(session.get("bytes_transferred", 0) or 0)

    high_risk = [c for c in commands if _is_high_risk_command(c)]
    sensitive = [f for f in files if _is_sensitive_file(f)]
    unique_bases = {_command_base(c) for c in commands} - {""}

    return SessionFeatures(
        session_id=session.get("session_id", ""),
        duration_seconds=duration,
        command_count=len(commands),
        high_risk_command_count=len(high_risk),
        high_risk_command_ratio=len(high_risk) / max(len(commands), 1),
        sensitive_file_count=len(sensitive),
        bytes_transferred=transferred,
        bytes_per_second=transferred / duration,
        privilege_escalations=int(session.get("privilege_escalations", 0) or 0),
        failed_auth_attempts=int(session.get("failed_auth_attempts", 0) or 0),
        unique_command_count=len(unique_bases),
    )
