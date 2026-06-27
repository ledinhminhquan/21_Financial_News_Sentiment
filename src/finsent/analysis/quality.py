"""Quality report (the P21 special quality analysis).

Pulls the headline classification metrics (Accuracy / Macro-F1 / ECE vs baselines) and the agent's
market-correlation behaviour (recovers the lead-lag on a real signal; the beta=0 control reports
no correlation) from a fresh evaluate() pass.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def quality_report(cfg: AppConfig = None, limit: Optional[int] = None, save: bool = True) -> Dict:
    cfg = cfg or AppConfig()
    try:
        from ..training.evaluate import evaluate
        rep = evaluate(cfg, limit=limit or 200, load_model=False, save=False)
    except Exception as exc:
        result = {"error": str(exc)}
        if save:
            _save(result)
        return result
    sys = rep["systems"]
    mk = rep["market_correlation_check"]
    result = {"n_test": rep["n_test"], "source": rep["source"], "model_name": rep["model_name"],
              "model_accuracy": sys["model"]["accuracy"], "model_macro_f1": sys["model"]["macro_f1"],
              "model_ece": sys["model"]["ece"],
              "lexicon_macro_f1": sys["lexicon"]["macro_f1"], "majority_macro_f1": sys["majority"]["macro_f1"],
              "random_macro_f1": sys["random"]["macro_f1"],
              "detects_real_corr": mk["detects_real_corr"], "control_abstains": mk["control_abstains"],
              "real_best_lag": mk["real_signal"]["best_lag"], "real_best_r": mk["real_signal"]["best_r"]}
    if save:
        _save(result)
    logger.info("quality: model acc=%s macro_f1=%s ece=%s detects_corr=%s control_abstains=%s",
                result["model_accuracy"], result["model_macro_f1"], result["model_ece"],
                result["detects_real_corr"], result["control_abstains"])
    return result


def _save(out: Dict) -> None:
    try:
        d = run_dir() / "quality"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"quality-{utc_stamp()}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        (d / "latest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.info("quality: could not save (%s)", exc)


__all__ = ["quality_report"]
