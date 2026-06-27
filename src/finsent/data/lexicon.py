"""Financial-sentiment lexicon - the offline rule classifier + a Loughran-McDonald-style baseline.

Polarity word lists for finance plus the vocabulary the synthetic generator draws on. Used three
ways: (1) to render synthetic headlines whose gold sentiment is known; (2) as the offline
``LexiconClassifier`` (count positive vs negative cues); (3) as a transparent finance-lexicon
baseline. Deliberately compact + interpretable (not a full LM dictionary).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

POSITIVE: List[str] = [
    "surge", "surges", "surged", "jump", "jumps", "soar", "soared", "rally", "rallied",
    "gain", "gains", "gained", "beat", "beats", "record", "profit", "profits", "growth",
    "upgrade", "upgraded", "strong", "robust", "outperform", "rebound", "rebounds", "boost",
    "bullish", "optimistic", "expansion", "rises", "climb", "climbs", "tops", "exceeds",
    "dividend", "buyback", "raises", "win", "wins", "approval", "breakthrough",
]
NEGATIVE: List[str] = [
    "plunge", "plunges", "plunged", "slump", "slumped", "fall", "falls", "fell", "drop",
    "drops", "decline", "declines", "loss", "losses", "miss", "misses", "downgrade",
    "downgraded", "weak", "weakness", "bearish", "warning", "warns", "cut", "cuts", "slowdown",
    "lawsuit", "probe", "fraud", "default", "bankruptcy", "layoffs", "recession", "sinks",
    "tumble", "tumbles", "shortfall", "writedown", "concerns", "fears", "selloff", "crash",
]
NEUTRAL_CUES: List[str] = [
    "reports", "announces", "to hold", "unchanged", "in line", "as expected", "maintains",
    "schedules", "appoints", "to meet", "comments", "statement", "update", "review", "flat",
    "steady", "reiterates", "confirms",
]

# Company / ticker fillers for the synthetic headlines.
COMPANIES: List[str] = [
    "TechCorp", "GlobalBank", "AutoMakers", "EnergyCo", "RetailGroup", "PharmaInc",
    "AirlinesLtd", "ChipMakers", "TelecomCo", "RealEstate Trust", "FoodBrands", "MiningCorp",
]
TOPICS: List[str] = [
    "quarterly earnings", "revenue", "guidance", "the new product", "the merger", "market share",
    "the regulator", "shares", "the outlook", "operating margin", "demand", "the dividend",
]

_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def polarity_counts(text: str) -> Tuple[int, int]:
    """(n_positive, n_negative) lexicon hits in the text."""
    toks = set(_tokens(text))
    pos = sum(1 for w in POSITIVE if w in toks)
    neg = sum(1 for w in NEGATIVE if w in toks)
    return pos, neg


def lexicon_label(text: str) -> Tuple[str, float]:
    """Rule label + a pseudo-confidence in [0,1]. Ties / no cues -> neutral."""
    pos, neg = polarity_counts(text)
    if pos == 0 and neg == 0:
        return "neutral", 0.5
    if pos == neg:
        return "neutral", 0.5
    total = pos + neg
    if pos > neg:
        return "positive", 0.5 + 0.5 * (pos - neg) / total
    return "negative", 0.5 + 0.5 * (neg - pos) / total


__all__ = ["POSITIVE", "NEGATIVE", "NEUTRAL_CUES", "COMPANIES", "TOPICS",
           "polarity_counts", "lexicon_label"]
