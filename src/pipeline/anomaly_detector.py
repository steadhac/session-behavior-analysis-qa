"""
Isolation Forest–based anomaly detector for session behavior analysis.

Design notes for QA:
- Outputs are nondeterministic across contamination settings and training sets.
  Tests should validate output *structure* and *relative ordering*, not exact scores.
- The summarizer is an optional callable so LLM calls can be mocked in tests.
- fit() and predict() are separated so the fitted model can be reused across
  multiple prediction batches (regression testing pattern).
"""

from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
from sklearn.ensemble import IsolationForest

from .feature_extractor import extract_features, SessionFeatures


@dataclass
class AnomalyDetectionResult:
    """Structured result for a single session's anomaly evaluation."""

    session_id: str
    is_anomaly: bool
    # Isolation Forest score_samples output: more negative = more anomalous.
    # Do NOT assert exact values in tests — assert is_anomaly and relative ranking.
    anomaly_score: float
    features: SessionFeatures
    summary: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "is_anomaly": self.is_anomaly,
            "anomaly_score": round(self.anomaly_score, 6),
            "privilege_escalations": self.features.privilege_escalations,
            "failed_auth_attempts": self.features.failed_auth_attempts,
            "high_risk_command_count": self.features.high_risk_command_count,
            "summary": self.summary,
        }


class SessionAnomalyDetector:
    """
    Wraps sklearn IsolationForest for session anomaly detection.

    Usage::

        detector = SessionAnomalyDetector(contamination=0.15)
        detector.fit(training_sessions)
        results = detector.predict(new_sessions)
    """

    def __init__(self, contamination: float = 0.1, random_state: int = 42, n_estimators: int = 100):
        if not 0.0 < contamination < 0.5:
            raise ValueError(f"contamination must be in (0, 0.5), got {contamination}")
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self._model: Optional[IsolationForest] = None
        self._is_fitted = False
        self._training_size: int = 0

    def fit(self, sessions: list) -> "SessionAnomalyDetector":
        """Fit the Isolation Forest on a list of raw session dicts."""
        if len(sessions) < 2:
            raise ValueError("Need at least 2 sessions to fit the detector")

        features_list = [extract_features(s) for s in sessions]
        X = np.array([f.to_array() for f in features_list])

        self._model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=self.n_estimators,
        )
        self._model.fit(X)
        self._is_fitted = True
        self._training_size = len(sessions)
        return self

    def predict(
        self,
        sessions: list,
        summarizer: Optional[Callable] = None,
    ) -> list:
        """
        Score sessions and return AnomalyDetectionResult objects.

        Args:
            sessions: Raw session dicts to evaluate.
            summarizer: Optional callable(session_dict, SessionFeatures) -> str.
                        Called only for flagged sessions. Pass a mock in tests
                        to avoid real LLM calls.

        Returns:
            List of AnomalyDetectionResult, one per input session, in the same order.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before predict()")

        features_list = [extract_features(s) for s in sessions]
        X = np.array([f.to_array() for f in features_list])

        labels = self._model.predict(X)
        scores = self._model.score_samples(X)

        results = []
        for session, features, label, score in zip(sessions, features_list, labels, scores):
            is_anomaly = bool(label == -1)
            summary = None
            if is_anomaly and summarizer is not None:
                summary = summarizer(session, features)
            results.append(AnomalyDetectionResult(
                session_id=session.get("session_id", ""),
                is_anomaly=is_anomaly,
                anomaly_score=float(score),
                features=features,
                summary=summary,
            ))

        return results

    def fit_predict(self, sessions: list, summarizer: Optional[Callable] = None) -> list:
        """Convenience method: fit on all sessions then score them."""
        return self.fit(sessions).predict(sessions, summarizer)

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def training_size(self) -> int:
        return self._training_size
