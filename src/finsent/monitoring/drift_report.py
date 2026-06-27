"""Production monitoring report from the serving job log (finsent_analyze JSONL).

Turns raw ``finsent_analyze`` events into a health picture: request volume, status mix, the
**abstain rate**, the mean sentiment index, the shift frequency, the mean correlation r, latency,
and a drift signal comparing a recent window to an earlier baseline (a swing in the mean sentiment
index, a rising abstain rate, or a collapsing correlation flags a regime change - the once-
significant sentiment-return link is non-stationary and must be re-estimated). Stdlib only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

_EVENT = "finsent_analyze"


def _read_logs(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("could not read job log %s: %s", path, exc)
        return rows
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 1)
    rank = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(float(ordered[rank]), 1)


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _window_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    statuses: Dict[str, int] = {}
    abst_rates: List[float] = []
    indices: List[float] = []
    shifts: List[float] = []
    corrs: List[float] = []
    lats: List[float] = []
    for r in rows:
        statuses[str(r.get("status", "?"))] = statuses.get(str(r.get("status", "?")), 0) + 1
        na, nc = r.get("n_articles"), r.get("n_confident")
        if _is_num(na) and na:
            abst_rates.append(1.0 - (nc / na if _is_num(nc) else 0.0))
        if _is_num(r.get("overall_index")):
            indices.append(float(r["overall_index"]))
        if _is_num(r.get("n_shifts")):
            shifts.append(float(r["n_shifts"]))
        if _is_num(r.get("corr_r")):
            corrs.append(float(r["corr_r"]))
        metrics = r.get("metrics") or {}
        if isinstance(metrics, dict) and _is_num(metrics.get("latency_ms")):
            lats.append(float(metrics["latency_ms"]))
    return {"n": n, "status_distribution": statuses, "mean_abstain_rate": _mean(abst_rates),
            "mean_sentiment_index": _mean(indices), "mean_shifts": _mean(shifts),
            "mean_corr_r": _mean(corrs), "mean_latency_ms": _mean(lats), "p95_latency_ms": _percentile(lats, 95)}


def _delta(base: Dict[str, Any], recent: Dict[str, Any], key: str) -> Optional[float]:
    a, b = base.get(key), recent.get(key)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(float(b) - float(a), 4)
    return None


def _drift(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(rows) < 6:
        return {"available": False, "reason": "need >=6 events to split baseline/recent windows"}
    half = len(rows) // 2
    base = _window_stats(rows[:half])
    recent = _window_stats(rows[half:])
    d_idx = _delta(base, recent, "mean_sentiment_index")
    d_ab = _delta(base, recent, "mean_abstain_rate")
    d_corr = _delta(base, recent, "mean_corr_r")
    flags: List[str] = []
    if d_idx is not None and abs(d_idx) > 0.3:
        flags.append("sentiment_regime_shift")
    if (d_ab or 0) > 0.15:
        flags.append("rising_abstain_rate")
    if d_corr is not None and abs(d_corr) > 0.25:
        flags.append("correlation_instability")
    return {"available": True, "baseline_window": base, "recent_window": recent,
            "delta_mean_sentiment_index": d_idx, "delta_mean_abstain_rate": d_ab,
            "delta_mean_corr_r": d_corr, "flags": flags, "alert": bool(flags)}


def _recommendations(overall: Dict[str, Any], drift: Dict[str, Any]) -> List[str]:
    recs: List[str] = []
    flags = drift.get("flags") or []
    ab = overall.get("mean_abstain_rate") or 0.0
    if ab > 0.4:
        recs.append("High abstain rate ({:.0%}): the classifier is uncertain on this news distribution - "
                    "re-train on recent labelled finance news.".format(ab))
    if "sentiment_regime_shift" in flags or "correlation_instability" in flags:
        recs.append("Sentiment / sentiment-return correlation has drifted vs the baseline window: the "
                    "relationship is non-stationary - RE-ESTIMATE the correlation, do not assume the prior link.")
    if not recs:
        recs.append("No action needed: monitoring metrics within healthy operating ranges.")
    return recs


def monitoring_report(cfg: AppConfig, log_path: Optional[str] = None, save: bool = True) -> Dict[str, Any]:
    path = Path(log_path) if log_path else cfg.serving.job_log_path
    rows = _read_logs(path)
    events = [r for r in rows if r.get("event", _EVENT) == _EVENT]
    if not events:
        logger.info("monitoring: no finsent_analyze events at %s", path)
        result = {"status": "no_data", "log_path": str(path), "n_events": 0, "request_volume": 0,
                  "overall": {"n": 0}, "drift": {"available": False, "reason": "no events"},
                  "recommendations": ["No job logs yet: exercise the agent / API to populate the log."],
                  "generated_at": utc_stamp()}
    else:
        overall = _window_stats(events)
        drift = _drift(events)
        result = {"status": "ok", "log_path": str(path), "n_events": len(events),
                  "request_volume": len(events), "overall": overall, "drift": drift,
                  "recommendations": _recommendations(overall, drift), "generated_at": utc_stamp()}
    if save:
        try:
            out = run_dir() / "monitoring"
            out.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(result, indent=2, ensure_ascii=False)
            (out / f"monitor-{utc_stamp()}.json").write_text(payload, encoding="utf-8")
            (out / "latest.json").write_text(payload, encoding="utf-8")
        except Exception as exc:
            logger.warning("monitoring: could not save report: %s", exc)
    logger.info("monitoring: %s events, abstain=%s mean_index=%s mean_r=%s drift_alert=%s",
                result["n_events"], result["overall"].get("mean_abstain_rate"),
                result["overall"].get("mean_sentiment_index"), result["overall"].get("mean_corr_r"),
                result.get("drift", {}).get("alert", False))
    return result


__all__ = ["monitoring_report"]
