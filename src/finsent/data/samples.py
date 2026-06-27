"""Seed news batch + price series for the offline pipeline (no torch/network)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig
from .synth_news import make_dataset


def seed_news(cfg: AppConfig = None, beta_override: Optional[float] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """A dated synthetic news batch + the aligned price series (the agent's input)."""
    cfg = cfg or AppConfig()
    ds = make_dataset(cfg, beta_override=beta_override)
    news = [{"id": n.id, "date": n.date, "text": n.text, "label": n.label} for n in ds.news]
    return news, ds.prices


def seed_eval(cfg: AppConfig = None, beta_override: Optional[float] = None):
    """A held-out synthetic dataset (different seed) for evaluation."""
    cfg = cfg or AppConfig()
    return make_dataset(cfg, beta_override=beta_override, seed_override=cfg.data.seed + 7000)


__all__ = ["seed_news", "seed_eval"]
