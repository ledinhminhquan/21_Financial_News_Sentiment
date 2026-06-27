"""Error analysis (offline): per-class P/R/F1, confusion, and the worst confident-but-wrong examples."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def error_analysis(cfg: AppConfig = None, limit: Optional[int] = None, save: bool = True) -> Dict:
    cfg = cfg or AppConfig()
    try:
        from ..data.dataset import load_sentiment_data
        from ..models.baseline import TfidfClassifier
        from ..models.sentiment import load_sentiment_model
        from ..training import metrics as M
        data = load_sentiment_data(cfg, limit=limit)
        model = load_sentiment_model(cfg, prefer="tfidf")
        if getattr(model, "name", "") not in ("finbert", "tfidf"):
            model = TfidfClassifier().fit(*data.train)
    except Exception as exc:
        return _stub(str(exc), save)

    tt, ty = data.test
    preds = model.predict(tt)
    yhat = [p[0] for p in preds]
    cm = M.classification_metrics(ty, yhat)
    worst: List[Dict[str, Any]] = []
    for text, gold, (lab, conf, _) in zip(tt, ty, preds):
        if lab != gold and len(worst) < 10:
            worst.append({"text": text[:160], "gold": gold, "pred": lab, "confidence": round(conf, 3)})
    result = {"n": len(tt), "model": getattr(model, "name", "?"), "accuracy": cm["accuracy"],
              "macro_f1": cm["macro_f1"], "per_class": cm["per_class"], "confusion_matrix": cm["confusion_matrix"],
              "labels": cm["labels"], "worst_examples": worst,
              "correct": sum(1 for a, b in zip(ty, yhat) if a == b),
              "wrong": sum(1 for a, b in zip(ty, yhat) if a != b)}
    if save:
        _save(result)
    logger.info("error analysis: acc=%s macro_f1=%s wrong=%d", cm["accuracy"], cm["macro_f1"], result["wrong"])
    return result


def _stub(error: str, save: bool) -> Dict:
    result = {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "per_class": {}, "confusion_matrix": [],
              "worst_examples": [], "correct": 0, "wrong": 0, "error": error}
    if save:
        _save(result)
    return result


def _save(result: Dict) -> None:
    try:
        d = run_dir() / "error_analysis"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"errors-{utc_stamp()}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "latest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.info("error_analysis: could not save (%s)", exc)


__all__ = ["error_analysis"]
