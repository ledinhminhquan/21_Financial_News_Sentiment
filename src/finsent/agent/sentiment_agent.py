"""The financial-sentiment agent - a deterministic FSM over the analysis pipeline.

    ingest (D1) -> classify (D2) -> calibrated abstention (D3) -> aggregate + shift-detect (D4)
        -> market correlation + report (D5)

Takes a batch of dated news (+ an optional price series) and returns the per-article sentiment, the
aggregated sentiment-index time series, detected shifts, and a significance-gated market
correlation - abstaining on low-confidence articles and reporting "no meaningful correlation" when
the signal is weak. Runs fully offline (TF-IDF / lexicon classifier + synthetic prices) and upgrades
to a fine-tuned FinBERT + a real price feed. Observational only - NOT investment advice.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from ..config import AppConfig, ensure_dirs
from ..logging_utils import JsonlLogger, get_logger
from . import tools
from .llm_orchestrator import LLMBrain
from .state import JobState, JobStatus, ToolTrace

logger = get_logger(__name__)


class SentimentAgent:
    def __init__(self, cfg: Optional[AppConfig] = None, *, model=None, load_model: bool = True):
        self.cfg = cfg or AppConfig()
        if model is None:
            from ..models.sentiment import load_sentiment_model
            model = load_sentiment_model(self.cfg, prefer="transformer" if load_model else "tfidf")
        self.model = model
        self.brain = LLMBrain(self.cfg.agent)
        ensure_dirs()
        self._log = JsonlLogger(self.cfg.serving.job_log_path) if self.cfg.serving.log_jobs else None

    def _step(self, job: JobState, name: str, fn: Callable[[], JobState], summary: str = "") -> JobState:
        t0 = time.perf_counter()
        try:
            job = fn()
            ok, err = True, None
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            ok, err = False, str(exc)
        job.add_trace(ToolTrace(tool=name, ok=ok, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                                summary=summary or name, error=err))
        return job

    def run(self, news: List[Dict[str, Any]], prices: Optional[List[Dict[str, Any]]] = None, *,
            save: bool = True) -> JobState:
        job = JobState()
        t0 = time.perf_counter()
        job = self._step(job, "ingest", lambda: tools.tool_ingest(job, news, self.cfg), "ingest gate (D1)")
        if job.status is not JobStatus.FAILED:
            job = self._step(job, "classify", lambda: tools.tool_classify(job, self.cfg, self.model),
                             "sentiment classify (D2)")
            job = self._step(job, "abstain", lambda: tools.tool_abstain(job, self.cfg),
                             "calibrated abstention (D3)")
            job = self._step(job, "aggregate", lambda: tools.tool_aggregate(job, self.cfg),
                             "aggregate + shift (D4)")
            job = self._step(job, "correlate", lambda: tools.tool_correlate(job, prices or [], self.cfg),
                             "market correlation (D5)")

        if self.brain.available():
            note = self.brain.note(job.overall_index, len(job.shifts),
                                   (job.correlation or {}).get("interpretation", ""))
            if note:
                job.metrics["brain_note"] = note
                job.metrics["brain_used"] = True

        job.metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        for attr in ("_valid", "_confident"):
            if hasattr(job, attr):
                delattr(job, attr)
        if save and self._log is not None:
            try:
                self._log.log("finsent_analyze", n_articles=job.n_articles, n_confident=job.n_confident,
                              n_abstained=job.n_abstained, overall_index=job.overall_index,
                              coverage=job.coverage, low_confidence=job.low_confidence,
                              n_shifts=len(job.shifts),
                              corr_r=(job.correlation or {}).get("contemporaneous", {}).get("r"),
                              status=job.status.value, metrics=job.metrics)
            except Exception:
                pass
        return job

    def analyze(self, news: List[Dict[str, Any]], prices: Optional[List[Dict[str, Any]]] = None) -> dict:
        job = self.run(news, prices, save=False)
        return {"n_articles": job.n_articles, "n_confident": job.n_confident, "n_abstained": job.n_abstained,
                "overall_index": job.overall_index, "coverage": job.coverage,
                "low_confidence": job.low_confidence, "n_windows": len(job.index_rows),
                "shifts": job.shifts, "correlation": job.correlation, "status": job.status.value,
                "classifier": job.model_versions.get("classifier", "?"),
                "disclaimer": "Observational sentiment analysis - NOT investment advice or prediction."}


_AGENT: Optional[SentimentAgent] = None


def get_agent(cfg: Optional[AppConfig] = None, **kwargs) -> SentimentAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = SentimentAgent(cfg, **kwargs)
    return _AGENT


__all__ = ["SentimentAgent", "get_agent"]
