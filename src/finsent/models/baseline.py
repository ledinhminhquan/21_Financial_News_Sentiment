"""Sentiment classifiers that need no torch - the offline core + the proposal's baselines.

All expose a uniform ``predict(texts) -> List[(label, confidence, {label: prob})]``:
* ``LexiconClassifier``  - finance-lexicon rule classifier (transparent baseline + offline stand-in);
* ``MajorityClassifier`` - always the majority class (neutral) - the imbalance floor;
* ``RandomClassifier``   - uniform random - the chance floor;
* ``TfidfClassifier``    - TF-IDF + logistic regression (the proposal's TF-IDF+linear baseline; gives
  calibrated-ish probabilities for the agent's abstention gate). Trains offline with sklearn.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import LABELS
from ..data import lexicon
from ..logging_utils import get_logger

logger = get_logger(__name__)

Prediction = Tuple[str, float, Dict[str, float]]


def _onehot(label: str, conf: float) -> Dict[str, float]:
    rest = (1.0 - conf) / 2.0
    return {l: (conf if l == label else rest) for l in LABELS}


class LexiconClassifier:
    name = "lexicon"
    version = "lexicon-1.0"

    def predict(self, texts: List[str]) -> List[Prediction]:
        out: List[Prediction] = []
        for t in texts:
            label, conf = lexicon.lexicon_label(t)
            out.append((label, conf, _onehot(label, conf)))
        return out


class MajorityClassifier:
    name = "majority"
    version = "baseline"

    def __init__(self, label: str = "neutral"):
        self.label = label

    def predict(self, texts: List[str]) -> List[Prediction]:
        return [(self.label, 1.0, _onehot(self.label, 1.0)) for _ in texts]


class RandomClassifier:
    name = "random"
    version = "baseline"

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def predict(self, texts: List[str]) -> List[Prediction]:
        out: List[Prediction] = []
        for _ in texts:
            label = self._rng.choice(LABELS)
            out.append((label, 1.0 / 3, {l: 1.0 / 3 for l in LABELS}))
        return out


class TfidfClassifier:
    name = "tfidf"
    version = "tfidf-1.0"

    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    def fit(self, texts: List[str], labels: List[str]) -> "TfidfClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
        ])
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: List[str]) -> List[Prediction]:
        if self.pipeline is None:
            raise RuntimeError("TfidfClassifier not fitted")
        classes = list(self.pipeline.classes_)
        probs = self.pipeline.predict_proba(texts)
        out: List[Prediction] = []
        for row in probs:
            pmap = {LABELS[i] if i < len(LABELS) else str(i): 0.0 for i in range(len(LABELS))}
            for cls, p in zip(classes, row):
                pmap[str(cls)] = float(p)
            label = max(pmap, key=pmap.get)
            out.append((label, float(pmap[label]), pmap))
        return out

    def save(self, path: str | Path) -> Path:
        import joblib
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> Optional["TfidfClassifier"]:
        import joblib
        p = Path(path)
        if not p.exists():
            return None
        try:
            return cls(joblib.load(p))
        except Exception as exc:
            logger.info("TfidfClassifier.load failed (%s)", exc)
            return None


def build_baselines(seed: int = 0) -> Dict[str, object]:
    return {"lexicon": LexiconClassifier(), "majority": MajorityClassifier(), "random": RandomClassifier(seed)}


__all__ = ["LexiconClassifier", "MajorityClassifier", "RandomClassifier", "TfidfClassifier", "build_baselines"]
