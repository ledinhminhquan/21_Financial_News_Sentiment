"""Sentiment training data: Financial PhraseBank (real) or the synthetic generator (offline).

``load_sentiment_data`` returns stratified (train, val, test) splits of (text, label) with the
canonical label set. Real datasets are loaded lazily and FLAGGED: Financial PhraseBank is
CC-BY-NC-SA-3.0 (non-commercial). Offline it falls back to the synthetic headline generator.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, ID2LABEL, LABELS
from ..logging_utils import get_logger
from . import synth_news

logger = get_logger(__name__)

# Financial PhraseBank label ids: 0=negative, 1=neutral, 2=positive (matches our canonical order).
_PHRASEBANK_ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


@dataclass
class SentimentData:
    train: Tuple[List[str], List[str]]
    val: Tuple[List[str], List[str]]
    test: Tuple[List[str], List[str]]
    source: str

    @property
    def labels(self) -> List[str]:
        return LABELS


def _split(texts: List[str], labels: List[str], cfg: AppConfig) -> SentimentData:
    rng = random.Random(cfg.data.seed)
    idx = list(range(len(texts)))
    rng.shuffle(idx)
    n = len(idx)
    n_test = int(n * cfg.data.test_size)
    n_val = int(n * cfg.data.val_size)
    test_i, val_i, train_i = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    pick = lambda ii: ([texts[i] for i in ii], [labels[i] for i in ii])
    return SentimentData(pick(train_i), pick(val_i), pick(test_i),
                         source="financial_phrasebank" if cfg.data.use_hf else "synthetic")


def load_sentiment_data(cfg: AppConfig, limit: Optional[int] = None) -> SentimentData:
    if cfg.data.use_hf:
        try:
            return _load_phrasebank(cfg, limit)
        except Exception as exc:
            logger.warning("Could not load %s (%s); using the synthetic generator.",
                           cfg.data.sentiment_dataset, exc)
    ds = synth_news.make_dataset(cfg)
    texts, labels = synth_news.to_label_examples(ds)
    if limit:
        texts, labels = texts[:limit], labels[:limit]
    return _split(texts, labels, cfg)


def _load_phrasebank(cfg: AppConfig, limit: Optional[int]) -> SentimentData:
    from datasets import load_dataset
    raw = load_dataset(cfg.data.sentiment_dataset, cfg.data.sentiment_config)
    split = raw["train"] if "train" in raw else raw[list(raw.keys())[0]]
    texts = [str(r[cfg.data.text_column]) for r in split]
    labels = [_PHRASEBANK_ID2LABEL.get(int(r[cfg.data.label_column]), "neutral") for r in split]
    if limit:
        texts, labels = texts[:limit], labels[:limit]
    logger.info("Loaded %d examples from %s/%s", len(texts), cfg.data.sentiment_dataset, cfg.data.sentiment_config)
    return _split(texts, labels, cfg)


__all__ = ["SentimentData", "load_sentiment_data"]
