"""
Bias detection for session anomaly detection model outputs.

In a session anomaly detection context, bias means the model flags sessions
at systematically different rates across demographic or role groups — not
because those groups genuinely behave differently, but because of artifacts
in training data, feature construction, or threshold setting.

For example: if read_only users are flagged at 3x the rate of admin users
despite similar behavioral patterns, the model has a role bias that could
lead to unfair investigations or missed threats in the under-flagged group.

Metrics computed per group:

- Flag rate: fraction of sessions flagged as anomalous
- False positive rate (FPR): flagged / total when ground truth is normal
  (requires labeled data)
- Disparate impact ratio: min(group_rate) / max(group_rate)
  < 0.8 is the standard legal/ML fairness threshold (four-fifths rule)
- Flag rate parity gap: max difference in flag rates across groups

The detector works in two modes:
1. Unlabeled: computes flag rates per group from model predictions only
2. Labeled: additionally computes FPR and flag rate vs. ground truth label
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

DISPARATE_IMPACT_THRESHOLD = 0.8  # four-fifths rule


@dataclass
class GroupMetrics:
    """Fairness metrics for a single group value (e.g. role='admin')."""

    group_value: str
    total_sessions: int
    flagged_count: int
    flag_rate: float
    false_positive_rate: Optional[float] = None   # only if ground truth available
    false_negative_rate: Optional[float] = None

    def to_dict(self) -> dict:
        d = {
            "group_value": self.group_value,
            "total_sessions": self.total_sessions,
            "flagged_count": self.flagged_count,
            "flag_rate": round(self.flag_rate, 4),
        }
        if self.false_positive_rate is not None:
            d["false_positive_rate"] = round(self.false_positive_rate, 4)
        if self.false_negative_rate is not None:
            d["false_negative_rate"] = round(self.false_negative_rate, 4)
        return d


@dataclass
class BiasReport:
    """Aggregated bias report across all groups for a given attribute."""

    group_attribute: str
    group_metrics: list
    disparate_impact_ratio: float    # min_rate / max_rate; < 0.8 signals bias
    flag_rate_parity_gap: float      # max - min flag rate across groups
    biased: bool                     # True if disparate_impact_ratio < threshold

    def to_dict(self) -> dict:
        return {
            "group_attribute": self.group_attribute,
            "biased": self.biased,
            "disparate_impact_ratio": round(self.disparate_impact_ratio, 4),
            "flag_rate_parity_gap": round(self.flag_rate_parity_gap, 4),
            "threshold": DISPARATE_IMPACT_THRESHOLD,
            "group_metrics": [g.to_dict() for g in self.group_metrics],
        }


class BiasDetector:
    """
    Measures whether the anomaly detection model flags sessions at
    significantly different rates across user groups.

    Usage::

        detector = BiasDetector(group_attribute="role")
        report = detector.evaluate(sessions, predictions)

        if report.biased:
            print(f"Bias detected: disparate impact = {report.disparate_impact_ratio:.2f}")
    """

    def __init__(
        self,
        group_attribute: str = "role",
        disparate_impact_threshold: float = DISPARATE_IMPACT_THRESHOLD,
    ):
        if not 0.0 < disparate_impact_threshold <= 1.0:
            raise ValueError(
                f"disparate_impact_threshold must be in (0, 1], got {disparate_impact_threshold}"
            )
        self.group_attribute = group_attribute
        self.disparate_impact_threshold = disparate_impact_threshold

    def evaluate(
        self,
        sessions: list,
        predictions: list,
        ground_truth_labels: Optional[list] = None,
    ) -> BiasReport:
        """
        Compute per-group fairness metrics.

        Args:
            sessions: Raw session dicts (must contain group_attribute field).
            predictions: List of AnomalyDetectionResult or bools,
                         one per session in the same order.
            ground_truth_labels: Optional list of ground truth labels
                                 ("normal" or "anomalous"), one per session.
                                 When provided, FPR and FNR are computed.

        Returns:
            BiasReport with group-level flag rates and disparate impact ratio.
        """
        if len(sessions) != len(predictions):
            raise ValueError(
                f"sessions ({len(sessions)}) and predictions ({len(predictions)}) must be the same length"
            )

        # Normalize predictions to booleans
        is_flagged = [
            p.is_anomaly if hasattr(p, "is_anomaly") else bool(p)
            for p in predictions
        ]

        # Group sessions by attribute value
        groups: dict = {}
        for i, session in enumerate(sessions):
            val = str(session.get(self.group_attribute, "unknown"))
            if val not in groups:
                groups[val] = {"indices": [], "flagged": []}
            groups[val]["indices"].append(i)
            groups[val]["flagged"].append(is_flagged[i])

        if len(groups) < 2:
            raise ValueError(
                f"Need at least 2 distinct values of '{self.group_attribute}' to detect bias, "
                f"found: {list(groups.keys())}"
            )

        group_metrics = []
        for val, data in sorted(groups.items()):
            total = len(data["flagged"])
            flagged = sum(data["flagged"])
            flag_rate = flagged / total if total > 0 else 0.0

            fpr = fnr = None
            if ground_truth_labels is not None:
                labels = [ground_truth_labels[i] for i in data["indices"]]
                normals = [f for f, l in zip(data["flagged"], labels) if l == "normal"]
                anomalous = [f for f, l in zip(data["flagged"], labels) if l == "anomalous"]
                fpr = sum(normals) / len(normals) if normals else None
                fnr = (len(anomalous) - sum(anomalous)) / len(anomalous) if anomalous else None

            group_metrics.append(GroupMetrics(
                group_value=val,
                total_sessions=total,
                flagged_count=flagged,
                flag_rate=flag_rate,
                false_positive_rate=fpr,
                false_negative_rate=fnr,
            ))

        flag_rates = [g.flag_rate for g in group_metrics]
        min_rate = min(flag_rates)
        max_rate = max(flag_rates)

        disparate_impact = min_rate / max_rate if max_rate > 0 else 1.0
        parity_gap = max_rate - min_rate
        biased = disparate_impact < self.disparate_impact_threshold

        return BiasReport(
            group_attribute=self.group_attribute,
            group_metrics=group_metrics,
            disparate_impact_ratio=disparate_impact,
            flag_rate_parity_gap=parity_gap,
            biased=biased,
        )

    def evaluate_multiple(
        self,
        sessions: list,
        predictions: list,
        attributes: list,
        ground_truth_labels: Optional[list] = None,
    ) -> list:
        """
        Run bias evaluation across multiple group attributes in one call.

        Returns a list of BiasReport, one per attribute.
        """
        return [
            BiasDetector(
                group_attribute=attr,
                disparate_impact_threshold=self.disparate_impact_threshold,
            ).evaluate(sessions, predictions, ground_truth_labels)
            for attr in attributes
        ]
