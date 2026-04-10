"""
Statistical drift detection for session feature distributions.

Drift occurs when the statistical properties of the data a model was trained
on differ from the data it sees in production. For session anomaly detection,
this means the baseline "normal" behavior has shifted — e.g., users now
routinely transfer more bytes than when the model was trained, causing the
model to flag legitimate sessions as anomalous.

Two types of drift are detected:

1. Feature drift (per-feature): uses the Kolmogorov-Smirnov two-sample test
   to compare the distribution of each numeric feature between a reference
   (training) dataset and a current (production) dataset.

2. Dataset drift: aggregates feature-level drift into an overall verdict.
   If more than `drift_threshold` fraction of features drift, the dataset
   is considered drifted and the model should be retrained.

Why KS test:
- Nonparametric — makes no assumption about distribution shape
- Sensitive to shifts in mean, variance, and shape
- Well-suited for the small-to-medium sample sizes typical in session data
- p-value threshold of 0.05 is the standard significance level for drift alerts
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from scipy import stats

from src.pipeline.feature_extractor import extract_features, SessionFeatures

P_VALUE_THRESHOLD = 0.05  # below this → statistically significant drift


@dataclass
class FeatureDriftResult:
    """Drift test result for a single feature."""

    feature_name: str
    ks_statistic: float    # 0–1: how different the distributions are
    p_value: float         # below P_VALUE_THRESHOLD → drift detected
    drifted: bool
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float

    @property
    def mean_shift(self) -> float:
        """Absolute change in mean between reference and current."""
        return abs(self.current_mean - self.reference_mean)

    def to_dict(self) -> dict:
        return {
            "feature": self.feature_name,
            "ks_statistic": round(self.ks_statistic, 4),
            "p_value": round(self.p_value, 4),
            "drifted": self.drifted,
            "reference_mean": round(self.reference_mean, 4),
            "current_mean": round(self.current_mean, 4),
            "mean_shift": round(self.mean_shift, 4),
        }


@dataclass
class DriftReport:
    """Aggregated drift report across all features."""

    feature_results: list
    drifted_features: list = field(default_factory=list)
    drift_score: float = 0.0        # fraction of features that drifted (0–1)
    dataset_drifted: bool = False   # True if drift_score > drift_threshold

    def to_dict(self) -> dict:
        return {
            "dataset_drifted": self.dataset_drifted,
            "drift_score": round(self.drift_score, 4),
            "drifted_feature_count": len(self.drifted_features),
            "total_feature_count": len(self.feature_results),
            "drifted_features": self.drifted_features,
            "feature_results": [r.to_dict() for r in self.feature_results],
        }


class DriftDetector:
    """
    Compares feature distributions between a reference dataset and a current
    dataset to detect statistical drift.

    Usage::

        detector = DriftDetector(drift_threshold=0.3)
        detector.fit(reference_sessions)
        report = detector.compare(current_sessions)

        if report.dataset_drifted:
            print("Model retraining recommended")
    """

    def __init__(self, drift_threshold: float = 0.3, p_value_threshold: float = P_VALUE_THRESHOLD):
        if not 0.0 < drift_threshold <= 1.0:
            raise ValueError(f"drift_threshold must be in (0, 1], got {drift_threshold}")
        self.drift_threshold = drift_threshold
        self.p_value_threshold = p_value_threshold
        self._reference_matrix: Optional[np.ndarray] = None
        self._feature_names: list = SessionFeatures.feature_names()

    def fit(self, reference_sessions: list) -> "DriftDetector":
        """Store the reference feature distribution from training/baseline data."""
        if len(reference_sessions) < 5:
            raise ValueError("Need at least 5 reference sessions for reliable drift detection")
        features = [extract_features(s).to_array() for s in reference_sessions]
        self._reference_matrix = np.array(features)
        return self

    def compare(self, current_sessions: list) -> DriftReport:
        """
        Run KS tests comparing current session features against the reference.

        Returns a DriftReport with per-feature results and an overall verdict.
        """
        if self._reference_matrix is None:
            raise RuntimeError("Call fit() before compare()")
        if len(current_sessions) < 2:
            raise ValueError("Need at least 2 current sessions to test for drift")

        current_matrix = np.array([extract_features(s).to_array() for s in current_sessions])

        feature_results = []
        drifted_features = []

        for i, name in enumerate(self._feature_names):
            ref_col = self._reference_matrix[:, i]
            cur_col = current_matrix[:, i]

            ks_stat, p_value = stats.ks_2samp(ref_col, cur_col)
            drifted = bool(p_value < self.p_value_threshold)

            result = FeatureDriftResult(
                feature_name=name,
                ks_statistic=float(ks_stat),
                p_value=float(p_value),
                drifted=drifted,
                reference_mean=float(np.mean(ref_col)),
                current_mean=float(np.mean(cur_col)),
                reference_std=float(np.std(ref_col)),
                current_std=float(np.std(cur_col)),
            )
            feature_results.append(result)
            if drifted:
                drifted_features.append(name)

        drift_score = len(drifted_features) / len(self._feature_names)
        dataset_drifted = drift_score > self.drift_threshold

        return DriftReport(
            feature_results=feature_results,
            drifted_features=drifted_features,
            drift_score=drift_score,
            dataset_drifted=dataset_drifted,
        )

    def fit_compare(self, reference_sessions: list, current_sessions: list) -> DriftReport:
        """Convenience: fit on reference then immediately compare current."""
        return self.fit(reference_sessions).compare(current_sessions)

    @property
    def is_fitted(self) -> bool:
        return self._reference_matrix is not None
