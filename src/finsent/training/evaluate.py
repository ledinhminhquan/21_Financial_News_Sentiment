"""Evaluation: sentiment classification (Accuracy/Macro-F1/per-class/ECE) vs baselines + the agent's
market-correlation behaviour (recovers the lead-lag on a real signal; abstains on a β=0 control).

Offline the "model" slot is the TF-IDF classifier (fit on the train split if not already saved);
on Colab it is the fine-tuned FinBERT. Baselines: finance lexicon, majority (neutral), random.
Results -> ``run_dir/eval.json``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..data.dataset import load_sentiment_data
from ..logging_utils import get_logger
from ..models.baseline import LexiconClassifier, MajorityClassifier, RandomClassifier, TfidfClassifier
from . import metrics as M

logger = get_logger(__name__)


def _eval_clf(clf, texts: List[str], gold: List[str]) -> Dict[str, Any]:
    preds = clf.predict(texts)
    yhat = [p[0] for p in preds]
    cm = M.classification_metrics(gold, yhat)
    confs = [p[1] for p in preds]
    correct = [a == b for a, b in zip(gold, yhat)]
    cm["ece"] = M.expected_calibration_error(confs, correct)
    return {"accuracy": cm["accuracy"], "macro_f1": cm["macro_f1"], "weighted_f1": cm["weighted_f1"],
            "ece": cm["ece"], "per_class": cm["per_class"], "confusion_matrix": cm["confusion_matrix"]}


def _load_model_for_eval(cfg: AppConfig, train, load_model: bool):
    if load_model:
        from ..models.sentiment import load_sentiment_model
        m = load_sentiment_model(cfg, prefer="transformer")
        if getattr(m, "name", "") == "finbert":
            return m, "finbert"
    saved = TfidfClassifier.load(cfg.model.baseline_path)
    if saved is not None:
        return saved, "tfidf(saved)"
    return TfidfClassifier().fit(*train), "tfidf"


def _agent_market_check(cfg: AppConfig) -> Dict[str, Any]:
    from ..agent.sentiment_agent import SentimentAgent
    from ..data import samples
    agent = SentimentAgent(cfg, load_model=False)
    news, prices = samples.seed_news(cfg)
    real = agent.analyze(news, prices)
    news0, prices0 = samples.seed_news(cfg, beta_override=0.0)
    ctrl = agent.analyze(news0, prices0)
    rc = real.get("correlation", {})
    cc = ctrl.get("correlation", {})
    return {
        "real_signal": {"status": real["status"], "best_lag": rc.get("lead_lag", {}).get("best_lag"),
                        "best_r": rc.get("lead_lag", {}).get("best_r"),
                        "significant": rc.get("contemporaneous", {}).get("significant")},
        "control_beta0": {"status": ctrl["status"],
                          "significant": cc.get("contemporaneous", {}).get("significant")},
        "detects_real_corr": real["status"] == "completed" and bool(rc.get("lead_significant") or
                             rc.get("contemporaneous", {}).get("significant")),
        "control_abstains": ctrl["status"] == "no_correlation",
    }


def evaluate(cfg: AppConfig, *, limit: Optional[int] = None, load_model: bool = True,
             save: bool = True) -> Dict[str, Any]:
    data = load_sentiment_data(cfg, limit=limit)
    tt, ty = data.test
    model, model_name = _load_model_for_eval(cfg, data.train, load_model)

    systems = {
        "model": {"name": model_name, **_eval_clf(model, tt, ty)},
        "lexicon": _eval_clf(LexiconClassifier(), tt, ty),
        "majority": _eval_clf(MajorityClassifier(), tt, ty),
        "random": _eval_clf(RandomClassifier(cfg.data.seed), tt, ty),
    }
    market = _agent_market_check(cfg)
    report = {
        "n_test": len(tt), "source": data.source, "model_name": model_name,
        "systems": systems, "market_correlation_check": market,
        "headline": {
            "model_accuracy": systems["model"]["accuracy"], "model_macro_f1": systems["model"]["macro_f1"],
            "model_ece": systems["model"]["ece"], "lexicon_macro_f1": systems["lexicon"]["macro_f1"],
            "majority_macro_f1": systems["majority"]["macro_f1"],
            "detects_real_corr": market["detects_real_corr"], "control_abstains": market["control_abstains"],
        },
    }
    if save:
        out = run_dir() / "eval.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("eval -> %s (model acc=%s macro_f1=%s ece=%s | detects_corr=%s control_abstains=%s)", out,
                    report["headline"]["model_accuracy"], report["headline"]["model_macro_f1"],
                    report["headline"]["model_ece"], market["detects_real_corr"], market["control_abstains"])
    return report


__all__ = ["evaluate"]
