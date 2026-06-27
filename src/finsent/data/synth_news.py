"""Synthetic financial-news + correlated-price generator - the offline spine.

A latent daily "market mood" (a smooth signal) drives both (a) the sentiment label distribution of
that day's headlines and (b) - with a lead-lag - the stock-index return series. So:

  * each headline carries an embedded GOLD sentiment label (built from the finance lexicon, so the
    lexicon/TF-IDF classifier can recover it);
  * the daily AGGREGATED sentiment index ~ the mood, and the index LEADS the price by ``lag`` days,
    giving a genuine, recoverable sentiment->return correlation for the market-correlation agent to
    find (and the eval to verify).

The whole pipeline (classify -> aggregate -> correlate -> agent -> eval -> tests) runs from this
with no torch / network. Mirrors the embedded-gold synthetic pattern of the other systems.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, SCORE
from ..logging_utils import get_logger
from . import lexicon

logger = get_logger(__name__)

_BASE_DATE = date(2023, 1, 2)

_POS_VERBS = ["surge", "jump", "soar", "rally", "climb", "gain"]
_NEG_VERBS = ["plunge", "slump", "tumble", "drop", "sink", "fall"]
_POS_TAIL = ["beat estimates", "record profit", "strong growth", "an upgrade", "robust demand",
             "a dividend raise"]
_NEG_TAIL = ["weak guidance", "a profit warning", "missed estimates", "a downgrade", "mounting losses",
             "a fraud probe"]
_NEU_TAIL = ["in line with expectations", "unchanged from last quarter", "as expected",
             "in a routine update", "ahead of the meeting", "with no major changes"]


@dataclass
class NewsItem:
    id: str
    day: int
    date: str
    text: str
    label: str
    score: int


@dataclass
class Dataset:
    news: List[NewsItem]
    prices: List[Dict[str, Any]]          # [{day, date, close, ret}]
    mood: List[float]
    meta: Dict[str, Any] = field(default_factory=dict)


def _iso(day: int) -> str:
    return (_BASE_DATE + timedelta(days=day)).isoformat()


def _mood_series(n_days: int, seed: int) -> List[float]:
    import numpy as np
    rng = np.random.RandomState(seed)
    t = np.arange(n_days)
    # smooth signal: two sinusoids + a slow random walk, scaled to ~[-1, 1]
    base = 0.6 * np.sin(2 * np.pi * t / 28.0) + 0.3 * np.sin(2 * np.pi * t / 9.0)
    walk = np.cumsum(rng.normal(0, 0.05, size=n_days))
    walk = walk - walk.mean()
    m = base + 0.5 * walk
    m = m / (np.abs(m).max() + 1e-9)
    return [float(x) for x in m]


def _label_probs(mood: float) -> Tuple[float, float, float]:
    """(p_neg, p_neu, p_pos) - neutral-heavy, shifted by the day's mood."""
    p_pos = min(0.95, max(0.02, 0.275 + 0.30 * mood))
    p_neg = min(0.95, max(0.02, 0.275 - 0.30 * mood))
    p_neu = max(0.05, 1.0 - p_pos - p_neg)
    s = p_pos + p_neg + p_neu
    return p_neg / s, p_neu / s, p_pos / s


def make_headline(label: str, rng: random.Random) -> str:
    company = rng.choice(lexicon.COMPANIES)
    topic = rng.choice(lexicon.TOPICS)
    if label == "positive":
        return f"{company} shares {rng.choice(_POS_VERBS)} as {topic} brings {rng.choice(_POS_TAIL)}"
    if label == "negative":
        return f"{company} shares {rng.choice(_NEG_VERBS)} on {rng.choice(_NEG_TAIL)} in {topic}"
    return f"{company} reports {topic} {rng.choice(_NEU_TAIL)}"


def make_dataset(cfg: Optional[AppConfig] = None, beta_override: Optional[float] = None,
                 seed_override: Optional[int] = None) -> Dataset:
    """Generate the synthetic news + price dataset.

    ``beta_override=0.0`` produces a CONTROL series with NO sentiment->return link (price is pure
    noise) - used to verify the market-correlation agent correctly reports "no meaningful
    correlation" / abstains, rather than hallucinating a signal.
    """
    import numpy as np
    cfg = cfg or AppConfig()
    dc = cfg.data
    seed = dc.seed if seed_override is None else seed_override
    rng = random.Random(seed)
    nprng = np.random.RandomState(seed + 1)
    n_days = dc.n_days
    mood = _mood_series(n_days, seed)

    per_day = max(1, dc.n_news // n_days)
    news: List[NewsItem] = []
    daily_index = [0.0] * n_days
    k = 0
    for t in range(n_days):
        p_neg, p_neu, p_pos = _label_probs(mood[t])
        day_scores = []
        for _ in range(per_day):
            label = rng.choices(["negative", "neutral", "positive"], weights=[p_neg, p_neu, p_pos])[0]
            text = make_headline(label, rng)
            news.append(NewsItem(id=f"n{k:05d}", day=t, date=_iso(t), text=text, label=label,
                                 score=SCORE[label]))
            day_scores.append(SCORE[label])
            k += 1
        daily_index[t] = float(np.mean(day_scores)) if day_scores else 0.0

    # price series: return[t] = beta * sentiment_index[t - lag] + noise  (sentiment LEADS price)
    beta = 0.012 if beta_override is None else float(beta_override)
    lag, noise_sd = cfg.market.max_lag // 3 + 1, 0.008
    prices: List[Dict[str, Any]] = []
    close = 1000.0
    for t in range(n_days):
        s = daily_index[t - lag] if t - lag >= 0 else 0.0
        ret = beta * s + float(nprng.normal(0, noise_sd))
        close *= (1.0 + ret)
        prices.append({"day": t, "date": _iso(t), "close": round(close, 4), "ret": round(ret, 6)})

    logger.info("synthetic dataset: %d headlines over %d days; price lead-lag lag=%d beta=%.3f",
                len(news), n_days, lag, beta)
    return Dataset(news=news, prices=prices, mood=mood,
                   meta={"beta": beta, "lag": lag, "noise_sd": noise_sd, "n_days": n_days,
                         "per_day": per_day})


def to_label_examples(ds: Dataset) -> Tuple[List[str], List[str]]:
    """(texts, gold label strings) for training/evaluating the classifier."""
    return [n.text for n in ds.news], [n.label for n in ds.news]


__all__ = ["NewsItem", "Dataset", "make_dataset", "make_headline", "to_label_examples"]
