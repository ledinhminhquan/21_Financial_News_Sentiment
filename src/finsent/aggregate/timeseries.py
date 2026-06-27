"""Aggregate per-article sentiment into a time-indexed sentiment INDEX + coverage.

Groups dated, classified articles into windows (daily / weekly), computes the mean sentiment score
per window (negative=-1, neutral=0, positive=+1), the positive/negative/neutral ratios, and the
article count (coverage). Confident-only articles (post-abstention) drive the index. Pure-python.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from ..config import SCORE
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _week_key(iso_date: str) -> str:
    from datetime import date
    y, m, d = (int(x) for x in iso_date.split("-"))
    iso = date(y, m, d).isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def aggregate(articles: List[Dict[str, Any]], window: str = "D", smooth_span: int = 1) -> List[Dict[str, Any]]:
    """articles: [{date, label, (score?)}] -> [{window, n, index, smoothed, pos, neu, neg}] sorted by window.

    ``index`` = mean sentiment score; ``pos/neu/neg`` = label ratios. A rolling mean of span
    ``smooth_span`` produces ``smoothed``.
    """
    buckets: Dict[str, List[str]] = defaultdict(list)
    for a in articles:
        key = a["date"] if window == "D" else _week_key(a["date"])
        buckets[key].append(a["label"])
    rows: List[Dict[str, Any]] = []
    for key in sorted(buckets):
        labels = buckets[key]
        n = len(labels)
        scores = [SCORE.get(l, 0) for l in labels]
        idx = sum(scores) / n if n else 0.0
        rows.append({"window": key, "n": n, "index": round(idx, 4),
                     "pos": round(labels.count("positive") / n, 4) if n else 0.0,
                     "neu": round(labels.count("neutral") / n, 4) if n else 0.0,
                     "neg": round(labels.count("negative") / n, 4) if n else 0.0})
    if smooth_span and smooth_span > 1 and rows:
        vals = [r["index"] for r in rows]
        for i, r in enumerate(rows):
            lo = max(0, i - smooth_span + 1)
            r["smoothed"] = round(sum(vals[lo:i + 1]) / (i - lo + 1), 4)
    else:
        for r in rows:
            r["smoothed"] = r["index"]
    return rows


def coverage(rows: List[Dict[str, Any]], min_articles: int) -> Dict[str, Any]:
    if not rows:
        return {"windows": 0, "covered": 0, "coverage": 0.0}
    covered = sum(1 for r in rows if r["n"] >= min_articles)
    return {"windows": len(rows), "covered": covered, "coverage": round(covered / len(rows), 4)}


def index_series(rows: List[Dict[str, Any]]) -> List[float]:
    return [r["smoothed"] for r in rows]


__all__ = ["aggregate", "coverage", "index_series"]
