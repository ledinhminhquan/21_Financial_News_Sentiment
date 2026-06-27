"""Fit + persist the TF-IDF baseline (the proposal's TF-IDF+linear comparison; also the offline core).

Needs only sklearn - runs with no torch. The agent picks up this fitted baseline automatically when
no fine-tuned transformer is present, so the offline pipeline classifies with graded probabilities
(realistic abstention) rather than the rule lexicon.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..config import AppConfig
from ..data.dataset import load_sentiment_data
from ..logging_utils import get_logger
from ..models.baseline import TfidfClassifier
from ..training import metrics as M

logger = get_logger(__name__)


def train_baseline(cfg: AppConfig, limit: Optional[int] = None) -> Dict:
    data = load_sentiment_data(cfg, limit=limit)
    clf = TfidfClassifier().fit(*data.train)
    path = clf.save(cfg.model.baseline_path)
    # quick test-split readout
    tt, ty = data.test
    preds = [p[0] for p in clf.predict(tt)] if tt else []
    cm = M.classification_metrics(ty, preds) if preds else {"accuracy": None, "macro_f1": None}
    logger.info("TF-IDF baseline -> %s | test acc=%s macro_f1=%s", path, cm.get("accuracy"), cm.get("macro_f1"))
    return {"baseline_path": str(path), "source": data.source, "n_train": len(data.train[0]),
            "test_accuracy": cm.get("accuracy"), "test_macro_f1": cm.get("macro_f1")}


__all__ = ["train_baseline"]
