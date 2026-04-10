"""
LangSmith-backed pipeline tracer for observability of the anomaly detection workflow.

Design:
- All traces are stored locally in self._traces regardless of LangSmith availability,
  so tests can assert on trace content without network calls.
- LangSmith emission is best-effort: failures are silently swallowed so that
  observability never blocks the pipeline.
- The @tracer.trace() decorator pattern mirrors LangChain's @traceable, making
  it easy to migrate to native LangSmith tracing later.
"""

import os
import time
import functools
from dataclasses import dataclass, field
from typing import Optional, Callable, Any


@dataclass
class TraceEvent:
    """Represents a single traced pipeline operation."""

    name: str
    inputs: dict
    outputs: dict = field(default_factory=dict)
    error: str = ""
    duration_ms: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return not self.error

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
            "metadata": self.metadata,
        }


class PipelineTracer:
    """
    Wraps pipeline functions to record execution traces and emit them to LangSmith.

    Usage::

        tracer = PipelineTracer(project_name="session-behavior-analysis-qa")

        @tracer.trace("anomaly_detection", metadata={"model": "isolation_forest"})
        def detect(sessions):
            ...
    """

    def __init__(self, project_name: Optional[str] = None):
        self.project_name = project_name or os.getenv(
            "LANGSMITH_PROJECT", "session-behavior-analysis-qa"
        )
        self._traces: list = []
        self._langsmith_enabled = bool(os.getenv("LANGSMITH_API_KEY"))

    def trace(self, name: str, metadata: Optional[dict] = None) -> Callable:
        """Decorator that wraps a function with timing, error capture, and LangSmith emission."""

        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                event = TraceEvent(
                    name=name,
                    inputs={
                        "positional_arg_count": len(args),
                        "keyword_args": list(kwargs.keys()),
                    },
                    metadata=metadata or {},
                )
                start = time.perf_counter()
                try:
                    result = func(*args, **kwargs)
                    event.outputs = {"success": True, "result_type": type(result).__name__}
                    return result
                except Exception as exc:
                    event.error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    event.duration_ms = (time.perf_counter() - start) * 1000
                    self._traces.append(event)
                    if self._langsmith_enabled:
                        try:
                            self._emit_to_langsmith(event)
                        except Exception:
                            pass

            return wrapper

        return decorator

    def _emit_to_langsmith(self, event: TraceEvent) -> None:
        """Best-effort LangSmith run creation. Never raises."""
        try:
            from langsmith import Client

            client = Client()
            client.create_run(
                name=event.name,
                inputs=event.inputs,
                outputs=event.outputs if event.succeeded else {},
                error=event.error or None,
                extra={"metadata": event.metadata},
                run_type="chain",
                project_name=self.project_name,
            )
        except Exception:
            pass

    @property
    def traces(self) -> list:
        """All recorded TraceEvent objects, in chronological order."""
        return list(self._traces)

    def get_traces_by_name(self, name: str) -> list:
        """Filter traces by operation name."""
        return [t for t in self._traces if t.name == name]

    def clear(self) -> None:
        """Reset the trace buffer (useful between test cases)."""
        self._traces.clear()

    def summary(self) -> dict:
        """Aggregate stats over all recorded traces."""
        if not self._traces:
            return {"total": 0, "errors": 0, "avg_duration_ms": 0.0, "success_rate": 1.0}

        errors = [t for t in self._traces if t.error]
        avg_ms = sum(t.duration_ms for t in self._traces) / len(self._traces)
        return {
            "total": len(self._traces),
            "errors": len(errors),
            "avg_duration_ms": round(avg_ms, 3),
            "success_rate": round(1.0 - len(errors) / len(self._traces), 4),
        }
