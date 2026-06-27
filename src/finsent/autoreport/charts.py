"""Matplotlib charts for the financial-sentiment report/slides.

  * a **Macro-F1** bar chart - the model vs lexicon / majority / random baselines;
  * a **sentiment-vs-market** timeline (the dashboard's headline plot, from a synthetic run);
  * a **calibration / quality** chart (Accuracy, Macro-F1, 1-ECE).

Returns saved PNG paths under ``run_dir()/report``; matplotlib lazy-imported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..logging_utils import get_logger
from . import artifact_loader as AL

logger = get_logger(__name__)

_MODEL = "#2b6cb0"
_BASE = "#9aa7b4"
_GOOD = "#2f855a"
_MKT = "#dd6b20"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def macro_f1_chart(arts: Dict[str, Any], out_path: Path) -> Optional[Path]:
    if not AL.has_eval(arts):
        return None
    systems = [("model", _MODEL), ("lexicon", _BASE), ("majority", "#cbd5e0"), ("random", "#e2e8f0")]
    try:
        plt = _mpl()
        labels, vals, colors = [], [], []
        for name, color in systems:
            v = AL.sys_metric(arts, name, "macro_f1")
            if v is not None:
                labels.append(name); vals.append(v * 100); colors.append(color)
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.bar(labels, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 105); ax.set_ylabel("Macro-F1 %")
        ax.set_title("Sentiment Macro-F1: model vs baselines")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("macro_f1_chart skipped (%s)", exc)
        return None


def timeline_chart(cfg, out_path: Path) -> Optional[Path]:
    """The sentiment-vs-market overlay from a synthetic agent run."""
    try:
        from ..agent.sentiment_agent import SentimentAgent
        from ..data import samples
        agent = SentimentAgent(cfg, load_model=False)
        news, prices = samples.seed_news(cfg)
        job = agent.run(news, prices, save=False)
        rows = job.index_rows
        if not rows:
            return None
        plt = _mpl()
        sent = [r["smoothed"] for r in rows]
        pbd = {p["date"]: p["close"] for p in prices}
        closes = [pbd.get(r["window"]) for r in rows]
        fig, ax1 = plt.subplots(figsize=(8.4, 3.4))
        ax1.plot(range(len(sent)), sent, color=_MODEL, label="sentiment index")
        ax1.axhline(0, color="#999", lw=0.6); ax1.set_ylim(-1, 1)
        ax1.set_ylabel("sentiment", color=_MODEL)
        xs = [i for i, c in enumerate(closes) if c is not None]
        ys = [c for c in closes if c is not None]
        if ys:
            ax2 = ax1.twinx(); ax2.plot(xs, ys, color=_MKT, alpha=0.8); ax2.set_ylabel("market", color=_MKT)
        ax1.set_xticks([])
        ax1.set_title("News-sentiment index vs market index (observational)")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("timeline_chart skipped (%s)", exc)
        return None


def quality_chart(arts: Dict[str, Any], out_path: Path) -> Optional[Path]:
    acc = AL.sys_metric(arts, "model", "accuracy")
    f1 = AL.sys_metric(arts, "model", "macro_f1")
    ece = AL.sys_metric(arts, "model", "ece")
    if acc is None and f1 is None:
        return None
    try:
        plt = _mpl()
        labels = ["Accuracy", "Macro-F1", "calibration\n(1-ECE)"]
        vals = [(acc or 0.0) * 100, (f1 or 0.0) * 100, (1.0 - (ece or 0.0)) * 100]
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        ax.bar(labels, vals, color=[_MODEL, _GOOD, "#553c9a"])
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 105); ax.set_ylabel("%")
        ax.set_title("Classifier quality + calibration")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("quality_chart skipped (%s)", exc)
        return None


def build_all(arts: Dict[str, Any], out_dir: Path, cfg=None) -> List[Tuple[str, Path]]:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return []
    charts: List[Tuple[str, Path]] = []
    jobs = [("macro_f1", lambda p: macro_f1_chart(arts, p)),
            ("timeline", lambda p: timeline_chart(cfg, p) if cfg else None),
            ("quality", lambda p: quality_chart(arts, p))]
    for name, fn in jobs:
        try:
            p = fn(out_dir / f"{name}.png")
        except Exception as exc:
            logger.info("chart %s skipped (%s)", name, exc)
            p = None
        if p:
            charts.append((name, p))
    return charts


__all__ = ["macro_f1_chart", "timeline_chart", "quality_chart", "build_all"]
