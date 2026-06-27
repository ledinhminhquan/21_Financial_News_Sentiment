"""The five agent tools (D1-D5). Each mutates the JobState and records a Decision.

D1 ingest -> D2 classify -> D3 calibrated abstention -> D4 aggregate + shift-detect -> D5 market
correlate + report. The sentiment model is injected (offline: TF-IDF / lexicon; Colab: FinBERT).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..aggregate.shift_detect import detect_shifts
from ..aggregate.timeseries import aggregate, coverage as cover_stats
from ..config import AppConfig, SCORE
from ..market.correlate import correlate
from . import policy
from .state import JobState, JobStatus


def _valid(article: Dict[str, Any], cfg: AppConfig) -> bool:
    t = (article.get("text") or "").strip()
    return len(t) >= cfg.agent.min_chars and bool(article.get("date"))


def tool_ingest(job: JobState, news: List[Dict[str, Any]], cfg: AppConfig) -> JobState:
    job.n_articles = len(news)
    valid = [a for a in news if _valid(a, cfg)]
    job._valid = valid  # type: ignore[attr-defined]
    branch, detail = policy.ingest_gate(len(news), len(valid), cfg.agent)
    job.add_decision("D1", "ingest_gate", branch, detail)
    job.status = JobStatus.FAILED if branch == "fail" else JobStatus.INGESTED
    return job


def tool_classify(job: JobState, cfg: AppConfig, model) -> JobState:
    valid = getattr(job, "_valid", [])
    texts = [a["text"] for a in valid]
    preds = model.predict(texts) if texts else []
    rows: List[Dict[str, Any]] = []
    for a, (label, conf, probs) in zip(valid, preds):
        ordered = sorted(probs.values(), reverse=True)
        margin = (ordered[0] - ordered[1]) if len(ordered) >= 2 else ordered[0] if ordered else 0.0
        rows.append({"id": a.get("id"), "date": a["date"], "text": a["text"], "label": label,
                     "confidence": round(float(conf), 4), "margin": round(float(margin), 4),
                     "gold": a.get("label")})
    job.predictions = rows
    job.model_versions["classifier"] = getattr(model, "version", getattr(model, "name", "?"))
    job.add_decision("D2", "classify", "ok", f"classified {len(rows)} articles with {job.model_versions['classifier']}")
    job.status = JobStatus.CLASSIFIED
    return job


def tool_abstain(job: JobState, cfg: AppConfig) -> JobState:
    confident, abstained = [], 0
    for r in job.predictions:
        if policy.abstain_article(r["confidence"], r["margin"], cfg.agent):
            r["abstained"] = True
            abstained += 1
        else:
            r["abstained"] = False
            confident.append(r)
    job._confident = confident  # type: ignore[attr-defined]
    job.n_confident = len(confident)
    job.n_abstained = abstained
    job.overall_index = round(sum(SCORE.get(r["label"], 0) for r in confident) / len(confident), 4) if confident else 0.0
    branch, detail = policy.confidence_branch(len(confident), len(job.predictions), cfg.agent)
    job.low_confidence = branch in ("many_abstained", "all_abstained")
    job.add_decision("D3", "calibrated_abstention", branch, detail)
    return job


def tool_aggregate(job: JobState, cfg: AppConfig) -> JobState:
    confident = getattr(job, "_confident", [])
    rows = aggregate(confident, window=cfg.aggregate.window, smooth_span=cfg.aggregate.smooth_span)
    job.index_rows = rows
    cov = cover_stats(rows, cfg.aggregate.min_articles_per_window)
    job.coverage = cov["coverage"]
    job.shifts = detect_shifts(rows, zscore=cfg.aggregate.shift_zscore)
    branch, detail = policy.coverage_gate(job.coverage, cfg.agent)
    if branch == "low_coverage":
        job.low_confidence = True
    job.add_decision("D4", "aggregate_shift", branch,
                     f"{detail}; {len(rows)} windows, {len(job.shifts)} shift(s)")
    job.status = JobStatus.AGGREGATED
    return job


def tool_correlate(job: JobState, prices: List[Dict[str, Any]], cfg: AppConfig) -> JobState:
    corr = correlate(job.index_rows, prices, cfg) if job.index_rows and prices else \
        {"status": "insufficient_overlap", "n_aligned": 0}
    job.correlation = corr
    branch, detail = policy.correlation_gate(corr, cfg.agent)
    job.add_decision("D5", "market_correlation", branch, detail)
    if branch in ("not_significant", "insufficient"):
        job.status = JobStatus.NO_CORRELATION
    elif job.low_confidence:
        job.status = JobStatus.LOW_CONFIDENCE
    else:
        job.status = JobStatus.COMPLETED
    return job


__all__ = ["tool_ingest", "tool_classify", "tool_abstain", "tool_aggregate", "tool_correlate"]
