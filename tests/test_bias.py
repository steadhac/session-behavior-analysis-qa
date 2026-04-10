"""
Tests for the bias detection module.

Demonstrates that the BiasDetector correctly identifies when a model
flags different user groups at disproportionate rates (disparate impact),
and validates the labeled evaluation mode (FPR/FNR computation).
"""

import pytest
from src.bias.detector import BiasDetector, BiasReport, GroupMetrics, DISPARATE_IMPACT_THRESHOLD


def make_sessions(roles: list) -> list:
    return [{"session_id": f"s{i}", "role": role} for i, role in enumerate(roles)]


# ===========================================================================
# Lifecycle
# ===========================================================================

@pytest.mark.bias
class TestBiasDetectorLifecycle:

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError, match="disparate_impact_threshold"):
            BiasDetector(disparate_impact_threshold=0.0)

    def test_mismatched_lengths_raises(self):
        sessions = make_sessions(["admin"] * 5)
        with pytest.raises(ValueError, match="same length"):
            BiasDetector().evaluate(sessions, [True] * 3)

    def test_single_group_raises(self):
        sessions = make_sessions(["admin"] * 10)
        with pytest.raises(ValueError, match="at least 2 distinct"):
            BiasDetector().evaluate(sessions, [True] * 10)

    def test_custom_group_attribute(self):
        sessions = [{"session_id": f"s{i}", "department": d}
                    for i, d in enumerate(["eng"] * 5 + ["ops"] * 5)]
        preds = [True] * 5 + [False] * 5
        report = BiasDetector(group_attribute="department").evaluate(sessions, preds)
        assert report.group_attribute == "department"


# ===========================================================================
# Behavioral correctness
# ===========================================================================

@pytest.mark.bias
class TestBiasDetectionBehavior:

    def test_equal_flag_rates_not_biased(self):
        """Both groups flagged at 50% → disparate impact = 1.0 → no bias."""
        sessions = make_sessions(["admin"] * 10 + ["engineer"] * 10)
        preds = [True] * 5 + [False] * 5 + [True] * 5 + [False] * 5
        report = BiasDetector().evaluate(sessions, preds)
        assert not report.biased
        assert report.disparate_impact_ratio == pytest.approx(1.0)

    def test_extreme_disparity_flagged_as_biased(self):
        """
        admin: 1/10 flagged (10%), read_only: 9/10 flagged (90%).
        Disparate impact = 0.1 / 0.9 ≈ 0.111 — well below 0.8 threshold.
        """
        sessions = make_sessions(["admin"] * 10 + ["read_only"] * 10)
        preds = [True] + [False] * 9 + [True] * 9 + [False]
        report = BiasDetector().evaluate(sessions, preds)
        assert report.biased
        assert report.disparate_impact_ratio == pytest.approx(1 / 9, rel=1e-3)

    def test_zero_flagged_no_bias(self):
        """No flags at all → max rate is 0 → disparate impact defaults to 1.0."""
        sessions = make_sessions(["admin"] * 5 + ["engineer"] * 5)
        report = BiasDetector().evaluate(sessions, [False] * 10)
        assert not report.biased

    def test_strict_threshold_flags_mild_disparity(self):
        """admin=40%, engineer=60% → ratio=0.667; biased at 0.8 threshold, not at 0.5."""
        sessions = make_sessions(["admin"] * 10 + ["engineer"] * 10)
        preds = [True] * 4 + [False] * 6 + [True] * 6 + [False] * 4
        assert BiasDetector(disparate_impact_threshold=0.8).evaluate(sessions, preds).biased
        assert not BiasDetector(disparate_impact_threshold=0.5).evaluate(sessions, preds).biased


# ===========================================================================
# Labeled evaluation (FPR / FNR)
# ===========================================================================

@pytest.mark.bias
class TestBiasLabeledEvaluation:

    def _make_labeled_fixture(self):
        """
        admin:    5 normal (2 flagged → FPR=0.4), 5 anomalous (4 flagged → FNR=0.2)
        read_only: 5 normal (4 flagged → FPR=0.8), 5 anomalous (2 flagged → FNR=0.6)
        """
        sessions = make_sessions(["admin"] * 10 + ["read_only"] * 10)
        preds = (
            [True, True, False, False, False]    # admin normal
            + [True, True, True, True, False]    # admin anomalous
            + [True, True, True, True, False]    # read_only normal
            + [True, True, False, False, False]  # read_only anomalous
        )
        labels = ["normal"] * 5 + ["anomalous"] * 5 + ["normal"] * 5 + ["anomalous"] * 5
        return sessions, preds, labels

    def test_fpr_computed_when_labels_provided(self):
        sessions, preds, labels = self._make_labeled_fixture()
        report = BiasDetector().evaluate(sessions, preds, ground_truth_labels=labels)
        for gm in report.group_metrics:
            assert gm.false_positive_rate is not None

    def test_fpr_absent_without_labels(self):
        sessions = make_sessions(["admin"] * 5 + ["engineer"] * 5)
        preds = [True] * 5 + [False] * 5
        report = BiasDetector().evaluate(sessions, preds)
        for gm in report.group_metrics:
            assert gm.false_positive_rate is None

    def test_admin_fpr_value(self):
        sessions, preds, labels = self._make_labeled_fixture()
        report = BiasDetector().evaluate(sessions, preds, ground_truth_labels=labels)
        admin = next(gm for gm in report.group_metrics if gm.group_value == "admin")
        assert admin.false_positive_rate == pytest.approx(0.4)

    def test_read_only_fpr_value(self):
        sessions, preds, labels = self._make_labeled_fixture()
        report = BiasDetector().evaluate(sessions, preds, ground_truth_labels=labels)
        read_only = next(gm for gm in report.group_metrics if gm.group_value == "read_only")
        assert read_only.false_positive_rate == pytest.approx(0.8)
