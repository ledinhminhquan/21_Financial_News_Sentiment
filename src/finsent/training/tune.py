"""Sweep the abstention confidence threshold - the accuracy / coverage / calibration trade-off.

Higher ``abstain_min_conf`` keeps only the most confident articles in the sentiment index (higher
precision, lower coverage). Reports, per threshold, the kept-article accuracy + the coverage, so the
operating point can be chosen transparently. Offline = the TF-IDF / lexicon classifier.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..data.dataset import load_sentiment_data
from ..logging_utils import get_logger
from ..models.baseline import TfidfClassifier
from ..models.sentiment import load_sentiment_model

logger = get_logger(__name__)


def tune(cfg: AppConfig, thresholds: Optional[List[float]] = None, save: bool = True,
         load_model: bool = True) -> Dict:
    thresholds = thresholds or [0.0, 0.45, 0.6, 0.75]
    data = load_sentiment_data(cfg)
    tt, ty = data.test
    model = load_sentiment_model(cfg, prefer="transformer" if load_model else "tfidf")
    if getattr(model, "name", "") not in ("finbert", "tfidf"):
        model = TfidfClassifier().fit(*data.train)
    preds = model.predict(tt)

    trials: List[Dict[str, Any]] = []
    for thr in thresholds:
        kept = [(p, g) for p, g in zip(preds, ty)
                if p[1] >= thr and (sorted(p[2].values(), reverse=True)[0] -
                                    (sorted(p[2].values(), reverse=True)[1] if len(p[2]) > 1 else 0.0)) >= 0.0]
        if kept:
            acc = sum(1 for (p, g) in kept if p[0] == g) / len(kept)
        else:
            acc = 0.0
        trials.append({"abstain_min_conf": thr, "coverage": round(len(kept) / max(1, len(ty)), 4),
                       "kept_accuracy": round(acc, 4), "n_kept": len(kept)})
    best = max(trials, key=lambda t: t["kept_accuracy"] * (t["coverage"] ** 0.5)) if trials else {}
    result = {"trials": trials, "best": best, "model": getattr(model, "name", "?")}
    if save:
        out = run_dir() / "tune"
        out.mkdir(parents=True, exist_ok=True)
        (out / "tune.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("tune: best abstain_min_conf=%s acc=%s cov=%s", best.get("abstain_min_conf"),
                    best.get("kept_accuracy"), best.get("coverage"))
    return result


__all__ = ["tune"]
