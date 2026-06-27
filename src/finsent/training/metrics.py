"""Metrics - sentiment classification (Accuracy / Macro-F1 / per-class / ECE) + correlation.

Classification metrics use sklearn when present with a pure-python fallback. Calibration (ECE) and
the correlation metrics (Pearson r + p-value, lead-lag cross-correlation) are computed with numpy so
the market-correlation analysis runs with no scipy/sklearn.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import LABELS


# ── classification ──────────────────────────────────────────────────────────────

def classification_metrics(y_true: List[str], y_pred: List[str],
                           labels: Optional[List[str]] = None) -> Dict:
    labels = labels or LABELS
    try:
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
            "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "labels": labels, "n": len(y_true),
        }
    except Exception:
        return _classification_metrics_py(y_true, y_pred, labels)


def _classification_metrics_py(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    n = len(y_true)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, n)
    per_class, f1s = {}, []
    idx = {l: i for i, l in enumerate(labels)}
    cm = [[0] * len(labels) for _ in labels]
    for a, b in zip(y_true, y_pred):
        if a in idx and b in idx:
            cm[idx[a]][idx[b]] += 1
    for l in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == l and b == l)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != l and b == l)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == l and b != l)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[l] = {"precision": prec, "recall": rec, "f1-score": f1,
                        "support": sum(1 for a in y_true if a == l)}
        f1s.append(f1)
    supports = [per_class[l]["support"] for l in labels]
    wf1 = sum(per_class[l]["f1-score"] * per_class[l]["support"] for l in labels) / max(1, n)
    return {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0, "weighted_f1": wf1,
            "per_class": per_class, "confusion_matrix": cm, "labels": labels, "n": n}


def expected_calibration_error(confidences: List[float], correct: List[bool], n_bins: int = 10) -> float:
    """ECE - the gap between confidence and accuracy across confidence bins. Lower is better."""
    if not confidences:
        return 0.0
    import numpy as np
    conf = np.asarray(confidences, dtype=float)
    acc = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return round(float(ece), 4)


# ── correlation ─────────────────────────────────────────────────────────────────

def pearson(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Pearson r + a two-sided p-value (t-approximation; numpy-only, no scipy)."""
    import numpy as np
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    n = len(a)
    if n < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 1.0
    r = float(np.corrcoef(a, b)[0, 1])
    r = max(-0.999999, min(0.999999, r))
    t = r * math.sqrt((n - 2) / (1 - r * r))
    # two-sided p-value via a normal approximation to the t-distribution (n>~30 typical here)
    p = 2.0 * (1.0 - _norm_cdf(abs(t)))
    return round(r, 4), round(float(p), 4)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def lead_lag(sentiment: Sequence[float], returns: Sequence[float], max_lag: int = 5) -> Dict:
    """Cross-correlation of sentiment vs returns over lags in [-max_lag, max_lag].

    lag>0 means sentiment LEADS returns by `lag` days (sentiment[t] vs returns[t+lag]).
    Returns the per-lag r and the best (max |r|) lag.
    """
    import numpy as np
    s = np.asarray(sentiment, dtype=float)
    r = np.asarray(returns, dtype=float)
    n = min(len(s), len(r))
    s, r = s[:n], r[:n]
    per_lag = []
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = s[:n - lag], r[lag:]
        else:
            a, b = s[-lag:], r[:n + lag]
        if len(a) >= 3:
            rr, pp = pearson(a, b)
        else:
            rr, pp = 0.0, 1.0
        per_lag.append({"lag": lag, "r": rr, "p": pp})
    best = max(per_lag, key=lambda d: abs(d["r"])) if per_lag else {"lag": 0, "r": 0.0, "p": 1.0}
    return {"per_lag": per_lag, "best_lag": best["lag"], "best_r": best["r"], "best_p": best["p"]}


__all__ = ["classification_metrics", "expected_calibration_error", "pearson", "lead_lag"]
