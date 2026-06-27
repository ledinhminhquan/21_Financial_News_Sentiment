"""Detect sentiment SHIFTS in the aggregated index - windows where the tone changes sharply.

Flags a window when the change from the previous window exceeds ``z`` standard deviations of the
historical window-to-window change (a simple, transparent change-point heuristic). Pure-python.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..logging_utils import get_logger

logger = get_logger(__name__)


def detect_shifts(rows: List[Dict[str, Any]], zscore: float = 1.5) -> List[Dict[str, Any]]:
    if len(rows) < 4:
        return []
    import numpy as np
    vals = np.asarray([r["smoothed"] for r in rows], dtype=float)
    deltas = np.diff(vals)
    mu, sd = float(deltas.mean()), float(deltas.std())
    if sd < 1e-9:
        return []
    shifts: List[Dict[str, Any]] = []
    for i, d in enumerate(deltas, start=1):
        z = (d - mu) / sd
        if abs(z) >= zscore:
            shifts.append({"window": rows[i]["window"], "from_index": rows[i - 1]["smoothed"],
                           "to_index": rows[i]["smoothed"], "delta": round(float(d), 4),
                           "zscore": round(float(z), 3),
                           "direction": "improving" if d > 0 else "deteriorating"})
    return shifts


__all__ = ["detect_shifts"]
