"""One-button autopilot: data -> baseline -> train-classifier -> evaluate -> tune -> error-analysis
-> quality -> benchmark -> demo -> monitoring -> report + slides + grade + bundle.

Each stage is isolated in its own try/except and never aborts. The FinBERT fine-tune is skipped when
torch/transformers are unavailable OR in offline mode (the base model cannot be downloaded);
everything else degrades to the TF-IDF / lexicon classifier + synthetic news + prices + the agent.
A zipped submission bundle is written.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import AppConfig, artifacts_dir, ensure_dirs
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)


def _step(steps: List[Dict], name: str, fn: Callable[[], Any], skip: bool = False, reason: str = "") -> Optional[Any]:
    if skip:
        logger.info("autopilot step %s skipped (%s)", name, reason)
        steps.append({"step": name, "status": "skipped", "reason": reason, "seconds": 0.0})
        return None
    t0 = time.perf_counter()
    try:
        out = fn()
        steps.append({"step": name, "status": "ok", "seconds": round(time.perf_counter() - t0, 2)})
        return out
    except Exception as exc:
        logger.warning("autopilot step %s failed: %s", name, exc)
        steps.append({"step": name, "status": "error", "error": str(exc),
                      "seconds": round(time.perf_counter() - t0, 2)})
        return None


def _finbert_training_feasible() -> tuple:
    if find_spec("torch") is None or find_spec("transformers") is None:
        return False, "torch/transformers not installed"
    if (os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true", "True")
            or os.environ.get("TRANSFORMERS_OFFLINE", "0") in ("1", "true", "True")):
        return False, "offline mode (HF_HUB_OFFLINE) - base model cannot be downloaded"
    return True, ""


def _demo_agent(cfg: AppConfig) -> Dict:
    from ..agent.sentiment_agent import SentimentAgent
    from ..data import samples
    agent = SentimentAgent(cfg, load_model=False)
    news, prices = samples.seed_news(cfg)
    job = agent.run(news, prices, save=False)
    news0, prices0 = samples.seed_news(cfg, beta_override=0.0)
    job0 = agent.run(news0, prices0, save=False)
    return {"real": {"index": job.overall_index, "shifts": len(job.shifts), "status": job.status.value,
                     "corr": (job.correlation or {}).get("interpretation")},
            "control_beta0": {"status": job0.status.value}}


def run_autopilot(cfg: AppConfig, title: str = None, author: str = None,
                  train: bool = True, limit: Optional[int] = None) -> Dict:
    ensure_dirs()
    title = title or cfg.project_title
    author = author or cfg.author
    steps: List[Dict] = []
    feasible, why = _finbert_training_feasible()
    can_train = train and feasible

    _step(steps, "prepare_data", lambda: __import__(
        "finsent.data.download_dataset", fromlist=["download_all"]).download_all(cfg))
    _step(steps, "train_baseline", lambda: __import__(
        "finsent.training.train_baseline", fromlist=["train_baseline"]).train_baseline(cfg, limit=limit))
    _step(steps, "train_classifier", lambda: __import__(
        "finsent.training.train_classifier", fromlist=["train_classifier"]).train_classifier(cfg, limit=limit),
        skip=not can_train, reason="train=False" if not train else why)

    _step(steps, "evaluate", lambda: __import__(
        "finsent.training.evaluate", fromlist=["evaluate"]).evaluate(cfg, save=True, load_model=can_train))
    _step(steps, "tune", lambda: __import__(
        "finsent.training.tune", fromlist=["tune"]).tune(cfg, save=True, load_model=can_train))
    _step(steps, "error_analysis", lambda: __import__(
        "finsent.analysis.error_analysis", fromlist=["error_analysis"]).error_analysis(cfg, save=True))
    _step(steps, "quality", lambda: __import__(
        "finsent.analysis.quality", fromlist=["quality_report"]).quality_report(cfg, save=True))
    _step(steps, "benchmark", lambda: __import__(
        "finsent.analysis.latency", fromlist=["benchmark"]).benchmark(cfg, n=8, warmup=2, save=True))
    _step(steps, "demo_agent", lambda: _demo_agent(cfg))
    _step(steps, "monitoring", lambda: __import__(
        "finsent.monitoring.drift_report", fromlist=["monitoring_report"]).monitoring_report(cfg))

    stamp = utc_stamp()
    sub = artifacts_dir() / "submission" / f"submission-{stamp}"
    sub.mkdir(parents=True, exist_ok=True)
    report = _step(steps, "report", lambda: __import__(
        "finsent.autoreport.report_pdf", fromlist=["generate_report"]).generate_report(
        cfg, title=title, author=author, out_path=sub / "report.pdf"))
    slides = _step(steps, "slides", lambda: __import__(
        "finsent.autoreport.slides_pptx", fromlist=["generate_slides"]).generate_slides(
        cfg, title=title, author=author, out_path=sub / "slides.pptx"))

    repo_root = Path(__file__).resolve().parents[3]
    checklist = _step(steps, "grading", lambda: __import__(
        "finsent.grading.checklist", fromlist=["build_checklist"]).build_checklist(repo_root))

    manifest = {"generated_at": utc_now_iso(), "title": title, "author": author,
                "student_id": cfg.student_id, "steps": steps, "grading_checklist": checklist}
    try:
        (sub / "submission_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.warning("manifest write failed: %s", exc)

    zip_path = None
    try:
        zip_path = sub / "submission_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sub.iterdir():
                if f.is_file() and f.name != "submission_bundle.zip":
                    z.write(f, f.name)
    except Exception as exc:
        logger.warning("bundle zip failed: %s", exc)
        zip_path = None

    logger.info("Autopilot done -> %s", sub)
    return {"steps": steps, "submission_dir": str(sub),
            "zip": str(zip_path) if zip_path else None,
            "report": str(report) if report else None,
            "slides": str(slides) if slides else None,
            "grade_summary": (checklist or {}).get("summary")}


__all__ = ["run_autopilot"]
