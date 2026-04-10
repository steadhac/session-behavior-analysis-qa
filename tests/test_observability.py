"""
Tests for the PipelineTracer observability layer.
"""

import time
import pytest
from unittest.mock import patch

from src.observability.tracer import PipelineTracer, TraceEvent


# ===========================================================================
# TraceEvent
# ===========================================================================

@pytest.mark.observability
class TestTraceEvent:

    def test_succeeded_flag(self):
        assert TraceEvent(name="ok", inputs={}).succeeded is True
        assert TraceEvent(name="err", inputs={}, error="boom").succeeded is False

    def test_to_dict_schema_and_rounding(self):
        d = TraceEvent(name="op", inputs={"a": 1}, outputs={"r": "ok"}, duration_ms=12.3456).to_dict()
        assert {"name", "inputs", "outputs", "error", "duration_ms", "metadata"}.issubset(d)
        assert d["duration_ms"] == pytest.approx(12.346, abs=1e-3)


# ===========================================================================
# Decorator behavior
# ===========================================================================

@pytest.mark.observability
class TestTracerDecorator:

    def test_trace_records_event_on_success(self, tracer):
        @tracer.trace("op", metadata={"k": "v"})
        def fn():
            return 42

        result = fn()
        assert result == 42
        assert len(tracer.traces) == 1
        event = tracer.traces[0]
        assert event.name == "op"
        assert event.metadata == {"k": "v"}
        assert event.duration_ms > 0
        assert event.succeeded

    def test_trace_records_error_without_swallowing(self, tracer):
        @tracer.trace("failing")
        def fn():
            raise ValueError("bad")

        with pytest.raises(ValueError, match="bad"):
            fn()

        assert len(tracer.traces) == 1
        event = tracer.traces[0]
        assert "ValueError" in event.error
        assert event.duration_ms > 0

    def test_multiple_calls_accumulate(self, tracer):
        @tracer.trace("step")
        def fn():
            return True

        for _ in range(4):
            fn()
        assert len(tracer.traces) == 4

    def test_functools_wraps_preserves_name(self, tracer):
        @tracer.trace("op")
        def my_function():
            return True

        assert my_function.__name__ == "my_function"


# ===========================================================================
# Summary statistics and management
# ===========================================================================

@pytest.mark.observability
class TestTracerManagement:

    def test_summary_empty(self, tracer):
        s = tracer.summary()
        assert s == {"total": 0, "errors": 0, "avg_duration_ms": 0.0, "success_rate": 1.0}

    def test_summary_with_mixed_results(self, tracer):
        @tracer.trace("ok")
        def succeed():
            return True

        @tracer.trace("bad")
        def fail():
            raise RuntimeError("simulated failure")

        succeed()
        succeed()
        succeed()
        with pytest.raises(RuntimeError):
            fail()

        s = tracer.summary()
        assert s["total"] == 4
        assert s["errors"] == 1
        assert s["success_rate"] == pytest.approx(0.75)

    def test_filter_by_name_and_clear(self, tracer):
        @tracer.trace("ingest")
        def ingest(): return True

        @tracer.trace("detect")
        def detect(): return True

        ingest()
        ingest()
        detect()

        assert len(tracer.get_traces_by_name("ingest")) == 2
        assert len(tracer.get_traces_by_name("detect")) == 1

        tracer.clear()
        assert tracer.traces == []

    def test_traces_property_returns_copy(self, tracer):
        @tracer.trace("op")
        def fn(): return True

        fn()
        tracer.traces.clear()  # mutate the copy
        assert len(tracer.traces) == 1  # internal state unchanged


# ===========================================================================
# LangSmith gating
# ===========================================================================

@pytest.mark.observability
class TestLangSmithGating:

    def test_emit_not_called_when_disabled(self, tracer):
        tracer._langsmith_enabled = False
        with patch.object(tracer, "_emit_to_langsmith") as mock_emit:
            @tracer.trace("op")
            def fn(): return True
            fn()
            mock_emit.assert_not_called()

    def test_emit_called_when_enabled(self, tracer):
        tracer._langsmith_enabled = True
        with patch.object(tracer, "_emit_to_langsmith") as mock_emit:
            @tracer.trace("op")
            def fn(): return True
            fn()
            mock_emit.assert_called_once()

    def test_emit_failure_does_not_block_pipeline(self, tracer):
        tracer._langsmith_enabled = True
        with patch.object(tracer, "_emit_to_langsmith", side_effect=Exception("network error")):
            @tracer.trace("critical")
            def fn(): return "result"
            assert fn() == "result"
