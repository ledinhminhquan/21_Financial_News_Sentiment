"""finsent - Financial News Sentiment Analysis (+ Market Correlation).

Classify the sentiment (positive / negative / neutral) of financial news, aggregate it into a
sentiment-index time series, detect sentiment shifts, and correlate it with a stock-market index
(observational, NOT investment advice). A fine-tuned FinBERT-family classifier is the trainable
core (with a TF-IDF + linear baseline); a deterministic agent classifies with calibrated
abstention, aggregates over time, runs the market correlation with significance gating, and
abstains on weak signals. Runs fully offline on a synthetic financial-news + price generator.
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Le Dinh Minh Quan"

__all__ = ["__version__", "__author__"]
