"""Correlate the news-sentiment index with stock-index returns - OBSERVATIONAL, with gating.

Aligns the daily sentiment index with the daily index return (by date), computes the contemporaneous
Pearson r + p-value and a lead-lag cross-correlation (does sentiment LEAD returns?), and gates the
verdict on |r| >= min and p < alpha. This is a descriptive, historical analysis - correlation is
NOT causation and the output is explicitly NOT an investment signal.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..config import AppConfig
from ..logging_utils import get_logger
from ..training.metrics import lead_lag, pearson

logger = get_logger(__name__)

_DISCLAIMER = ("Observational, historical correlation only - NOT a prediction or investment signal. "
               "Correlation does not imply causation.")


def correlate(index_rows: List[Dict[str, Any]], price_rows: List[Dict[str, Any]], cfg: AppConfig) -> Dict[str, Any]:
    mc = cfg.market
    price_by_date = {r["date"]: r["ret"] for r in price_rows if r.get("date") is not None}
    aligned_s, aligned_r, dates = [], [], []
    for row in index_rows:
        d = row["window"]
        if d in price_by_date:
            aligned_s.append(row["smoothed"])
            aligned_r.append(price_by_date[d])
            dates.append(d)

    n = len(aligned_s)
    if n < 5:
        return {"status": "insufficient_overlap", "n_aligned": n, "disclaimer": _DISCLAIMER}

    r, p = pearson(aligned_s, aligned_r)
    ll = lead_lag(aligned_s, aligned_r, max_lag=mc.max_lag)
    significant = abs(r) >= mc.min_abs_corr and p < mc.significance_alpha
    lead_significant = abs(ll["best_r"]) >= mc.min_abs_corr and ll["best_p"] < mc.significance_alpha

    if ll["best_lag"] > 0 and lead_significant:
        interp = (f"News sentiment appears to LEAD index returns by ~{ll['best_lag']} day(s) "
                  f"(r={ll['best_r']}).")
    elif ll["best_lag"] < 0 and lead_significant:
        interp = (f"Index returns appear to LEAD news sentiment by ~{abs(ll['best_lag'])} day(s) "
                  f"(r={ll['best_r']}).")
    elif significant:
        interp = f"Sentiment and returns move together contemporaneously (r={r})."
    else:
        interp = "No statistically meaningful sentiment-return correlation in this window."

    return {
        "status": "ok", "n_aligned": n, "date_range": [dates[0], dates[-1]] if dates else None,
        "contemporaneous": {"r": r, "p": p, "significant": bool(significant)},
        "lead_lag": ll, "lead_significant": bool(lead_significant),
        "direction": "positive" if r > 0 else "negative",
        "interpretation": interp, "disclaimer": _DISCLAIMER,
    }


__all__ = ["correlate"]
