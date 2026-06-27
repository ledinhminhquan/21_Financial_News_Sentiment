"""Collect generated run artifacts into one dict for the report + slides generators.

Reads the JSON under ``run_dir()`` - the eval (model vs baselines Accuracy/Macro-F1/ECE + the
market-correlation check), the error analysis, the quality report, a latency benchmark, the tune
sweep, and a monitoring snapshot - plus the trained-classifier metadata. Every read is defensive.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import AppConfig, run_dir
from ..models.model_registry import read_metadata, resolve_latest


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def load_artifacts(cfg: AppConfig) -> Dict[str, Any]:
    rd = run_dir()
    arts: Dict[str, Any] = {
        "eval": _load_json(rd / "eval.json"),
        "error_analysis": _load_json(rd / "error_analysis" / "latest.json"),
        "quality": _load_json(rd / "quality" / "latest.json"),
        "benchmark": _load_json(rd / "benchmark" / "latest.json"),
        "tune": _load_json(rd / "tune" / "tune.json"),
        "monitoring": _load_json(rd / "monitoring" / "latest.json"),
    }
    try:
        latest = resolve_latest(cfg.model.output_dir)
        arts["model_meta"] = read_metadata(latest) if latest else {}
    except Exception:
        arts["model_meta"] = {}
    return arts


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def systems(arts: Dict[str, Any]) -> Dict[str, Any]:
    return (arts.get("eval") or {}).get("systems") or {}


def sys_metric(arts: Dict[str, Any], system: str, key: str) -> Optional[float]:
    return _num((systems(arts).get(system) or {}).get(key))


def headline(arts: Dict[str, Any], key: str) -> Any:
    return ((arts.get("eval") or {}).get("headline") or {}).get(key)


def market_check(arts: Dict[str, Any]) -> Dict[str, Any]:
    return (arts.get("eval") or {}).get("market_correlation_check") or {}


def has_eval(arts: Dict[str, Any]) -> bool:
    return bool(systems(arts))


def model_name(arts: Dict[str, Any]) -> str:
    return str((arts.get("eval") or {}).get("model_name") or "tfidf")


def model_version(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    return str(mv.get("version") or "untrained (TF-IDF/lexicon)")


def base_model(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    return str(mv.get("base_model") or "ProsusAI/finbert")


def confusion(arts: Dict[str, Any]):
    return (systems(arts).get("model") or {}).get("confusion_matrix")


def latency(arts: Dict[str, Any], pct: str = "p50") -> Optional[float]:
    b = (arts.get("benchmark") or {}).get("latency_ms") or {}
    return _num(b.get(pct))


def read_doc(name: str) -> str:
    p = repo_root() / "docs" / name
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


__all__ = ["load_artifacts", "read_doc", "repo_root", "systems", "sys_metric", "headline",
           "market_check", "has_eval", "model_name", "model_version", "base_model", "confusion", "latency"]
