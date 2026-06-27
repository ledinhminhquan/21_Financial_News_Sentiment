"""Job state + trace structures for the financial-sentiment agent (a deterministic FSM)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    INGESTED = "ingested"
    CLASSIFIED = "classified"
    AGGREGATED = "aggregated"
    CORRELATED = "correlated"
    COMPLETED = "completed"
    LOW_CONFIDENCE = "low_confidence"
    NO_CORRELATION = "no_correlation"
    FAILED = "failed"


@dataclass
class ToolTrace:
    tool: str
    ok: bool
    latency_ms: float
    summary: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "latency_ms": self.latency_ms,
                "summary": self.summary, "error": self.error}


@dataclass
class Decision:
    id: str
    name: str
    branch: str
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "branch": self.branch, "detail": self.detail}


@dataclass
class JobState:
    n_articles: int = 0
    n_confident: int = 0
    n_abstained: int = 0
    overall_index: float = 0.0            # mean confident sentiment score
    coverage: float = 0.0
    low_confidence: bool = False
    index_rows: List[Dict[str, Any]] = field(default_factory=list)
    shifts: List[Dict[str, Any]] = field(default_factory=list)
    correlation: Dict[str, Any] = field(default_factory=dict)
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    status: JobStatus = JobStatus.INGESTED
    decisions: List[Decision] = field(default_factory=list)
    trace: List[ToolTrace] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    model_versions: Dict[str, str] = field(default_factory=dict)

    def add_decision(self, id: str, name: str, branch: str, detail: str = "") -> None:
        self.decisions.append(Decision(id=id, name=name, branch=branch, detail=detail))

    def add_trace(self, trace: ToolTrace) -> None:
        self.trace.append(trace)

    def to_dict(self) -> Dict[str, Any]:
        return {"n_articles": self.n_articles, "n_confident": self.n_confident,
                "n_abstained": self.n_abstained, "overall_index": round(self.overall_index, 4),
                "coverage": round(self.coverage, 4), "low_confidence": self.low_confidence,
                "index_rows": self.index_rows, "shifts": self.shifts, "correlation": self.correlation,
                "status": self.status.value, "decisions": [d.to_dict() for d in self.decisions],
                "trace": [t.to_dict() for t in self.trace], "metrics": self.metrics,
                "model_versions": self.model_versions}


__all__ = ["JobStatus", "ToolTrace", "Decision", "JobState"]
