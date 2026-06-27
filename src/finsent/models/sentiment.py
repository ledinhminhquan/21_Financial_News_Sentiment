"""Unified sentiment-model loader: trained transformer > fitted TF-IDF > lexicon.

The agent + eval call ``load_sentiment_model`` and get something with a uniform
``predict(texts) -> [(label, confidence, {label: prob})]`` + ``.name`` + ``.version``.
Offline (no torch / no trained model) it returns the fitted TF-IDF baseline if present, else the
finance-lexicon classifier - so the whole pipeline runs with no torch/network.
"""

from __future__ import annotations

from typing import Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from .baseline import LexiconClassifier, TfidfClassifier

logger = get_logger(__name__)


def load_sentiment_model(cfg: AppConfig, prefer: str = "transformer"):
    if prefer == "transformer":
        try:
            from .classifier import FinbertClassifier
            from .model_registry import resolve_latest
            latest = resolve_latest(cfg.model.output_dir)
            if latest is not None:
                clf = FinbertClassifier.from_pretrained(str(latest), version=getattr(latest, "name", "finbert"))
                if clf is not None:
                    logger.info("loaded fine-tuned transformer from %s", latest)
                    return clf
        except Exception as exc:
            logger.info("transformer load skipped (%s)", exc)
    # offline: fitted TF-IDF baseline if present, else the lexicon
    tfidf = TfidfClassifier.load(cfg.model.baseline_path)
    if tfidf is not None:
        return tfidf
    return LexiconClassifier()


def load_zero_shot_reference(cfg: AppConfig):
    """The zero-shot FinBERT reference baseline (Colab only); None offline."""
    try:
        from .classifier import FinbertClassifier
        return FinbertClassifier.from_pretrained(cfg.model.zero_shot_reference, version="finbert-zeroshot")
    except Exception as exc:
        logger.info("zero-shot reference unavailable (%s)", exc)
        return None


__all__ = ["load_sentiment_model", "load_zero_shot_reference"]
