"""FinBERT-family transformer sentiment classifier (Colab; the trainable core).

Wraps a HF ``AutoModelForSequenceClassification`` + tokenizer. ``predict`` returns probabilities
keyed by the model's OWN ``id2label`` names normalized to {negative, neutral, positive} - this
matters because zero-shot ``ProsusAI/finbert`` orders its labels positive/negative/neutral, unlike
our negative/neutral/positive, so we map by NAME, never by index. Imported only when torch is
available; offline the TF-IDF / lexicon classifiers stand in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import LABELS
from ..logging_utils import get_logger

logger = get_logger(__name__)

Prediction = Tuple[str, float, Dict[str, float]]

_ALIASES = {
    "positive": "positive", "pos": "positive", "bullish": "positive", "label_2": "positive",
    "negative": "negative", "neg": "negative", "bearish": "negative", "label_0": "negative",
    "neutral": "neutral", "neu": "neutral", "label_1": "neutral",
}


def _normalize_label(name: str) -> str:
    key = str(name).strip().lower()
    return _ALIASES.get(key, key if key in LABELS else "neutral")


class FinbertClassifier:
    name = "finbert"

    def __init__(self, model, tokenizer, id2label: Dict[int, str], version: str = "finbert"):
        self.model = model
        self.tok = tokenizer
        self.id2label = id2label
        self.version = version
        self._torch = __import__("torch")

    def predict(self, texts: List[str], batch_size: int = 32) -> List[Prediction]:
        torch = self._torch
        self.model.eval()
        out: List[Prediction] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i + batch_size]
                enc = self.tok(chunk, return_tensors="pt", truncation=True, padding=True, max_length=128)
                enc = {k: v.to(self.model.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    pmap = {l: 0.0 for l in LABELS}
                    for idx, p in enumerate(row):
                        pmap[_normalize_label(self.id2label.get(idx, str(idx)))] += float(p)
                    label = max(pmap, key=pmap.get)
                    out.append((label, float(pmap[label]), pmap))
        return out

    @classmethod
    def from_pretrained(cls, model_id_or_dir: str, version: Optional[str] = None) -> Optional["FinbertClassifier"]:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_id_or_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_id_or_dir)
            model.to("cuda" if torch.cuda.is_available() else "cpu")
            id2label = {int(k): v for k, v in model.config.id2label.items()}
            return cls(model, tok, id2label, version=version or str(model_id_or_dir).split("/")[-1])
        except Exception as exc:
            logger.info("FinbertClassifier.from_pretrained(%s) failed (%s)", model_id_or_dir, exc)
            return None


__all__ = ["FinbertClassifier"]
