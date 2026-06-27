"""Pure decision helpers for the financial-sentiment agent (no I/O, easy to unit-test).

Each function returns a (branch, detail) pair the agent records as a Decision (D1-D5).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..config import AgentConfig


def ingest_gate(n_articles: int, n_valid: int, cfg: AgentConfig) -> Tuple[str, str]:
    """D1 - enough non-empty articles to analyse?"""
    if n_valid < cfg.min_articles:
        return "fail", f"only {n_valid} valid articles (< {cfg.min_articles})"
    return "proceed", f"{n_valid}/{n_articles} valid articles"


def abstain_article(confidence: float, top2_margin: float, cfg: AgentConfig) -> bool:
    """D3 - exclude a low-confidence / low-margin article from the sentiment index."""
    return confidence < cfg.abstain_min_conf or top2_margin < cfg.abstain_min_margin


def confidence_branch(n_confident: int, n_total: int, cfg: AgentConfig) -> Tuple[str, str]:
    """D3 summary branch."""
    if n_total == 0 or n_confident == 0:
        return "all_abstained", "no confident articles"
    frac = n_confident / n_total
    return ("confident", f"{n_confident}/{n_total} articles confident") if frac >= 0.5 else \
           ("many_abstained", f"only {n_confident}/{n_total} articles confident")


def coverage_gate(coverage: float, cfg: AgentConfig) -> Tuple[str, str]:
    """D4 - is the time-series coverage high enough to trust the index?"""
    if coverage < cfg.min_index_coverage:
        return "low_coverage", f"coverage {coverage:.2f} < {cfg.min_index_coverage}"
    return "ok", f"coverage {coverage:.2f}"


def correlation_gate(correlation: Dict, cfg: AgentConfig) -> Tuple[str, str]:
    """D5 - report the correlation only if it is statistically meaningful."""
    if correlation.get("status") != "ok":
        return "insufficient", correlation.get("status", "no correlation result")
    contemp = correlation.get("contemporaneous", {})
    if correlation.get("lead_significant") or contemp.get("significant"):
        return "significant", correlation.get("interpretation", "significant correlation")
    if cfg.require_significant_corr:
        return "not_significant", "no statistically meaningful sentiment-return correlation"
    return "reported", "correlation reported (significance not required)"


__all__ = ["ingest_gate", "abstain_article", "confidence_branch", "coverage_gate", "correlation_gate"]
