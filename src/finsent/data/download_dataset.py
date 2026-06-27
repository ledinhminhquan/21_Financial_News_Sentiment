"""Prefetch + sanity-check: probe the classifier model + the sentiment corpus, report the synthetic
seed stats. Degrades gracefully. (Market prices are pulled at runtime, never cached/redistributed.)
"""

from __future__ import annotations

from typing import Any, Dict

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _probe(loader) -> Dict[str, Any]:
    try:
        return {"ok": True, **loader()}
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": str(exc)}


def download_all(cfg: AppConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {"classifier": {}, "corpus": {}, "synthetic": {}}

    def clf_probe():
        from transformers import AutoTokenizer  # noqa: F401
        AutoTokenizer.from_pretrained(cfg.model.base_model)
        return {"model": cfg.model.base_model, "reachable": True}

    def corpus_probe():
        from datasets import load_dataset
        ds = load_dataset(cfg.data.sentiment_dataset, cfg.data.sentiment_config, split="train")
        return {"dataset": cfg.data.sentiment_dataset, "config": cfg.data.sentiment_config,
                "n": len(ds), "license": "CC-BY-NC-SA-3.0 (NON-COMMERCIAL - flagged)"}

    out["classifier"] = _probe(clf_probe)
    out["corpus"] = _probe(corpus_probe) if cfg.data.use_hf else \
        {"ok": True, "note": "use_hf off; synthetic generator is the offline default. Financial PhraseBank "
                             "is CC-BY-NC-SA-3.0 (non-commercial) - see docs/data_card.md"}

    from .synth_news import make_dataset
    ds = make_dataset(cfg)
    out["synthetic"] = {"ok": True, "n_news": len(ds.news), "n_days": ds.meta["n_days"],
                        "price_lead_lag": ds.meta["lag"], "beta": ds.meta["beta"]}
    logger.info("download_all: classifier=%s corpus=%s synthetic=%d headlines",
                out["classifier"].get("ok"), out["corpus"].get("ok"), out["synthetic"]["n_news"])
    return out


__all__ = ["download_all"]
