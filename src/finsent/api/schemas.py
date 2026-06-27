"""Pydantic request/response schemas for the financial-sentiment API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class NewsItemIn(BaseModel):
    date: str = Field(..., description="ISO date, e.g. 2023-03-15")
    text: str = Field(..., description="The financial-news headline / sentence")
    id: Optional[str] = None


class AnalyzeRequest(BaseModel):
    news: Optional[List[NewsItemIn]] = Field(None, description="A batch of dated financial news")
    prices: Optional[List[Dict[str, Any]]] = Field(None, description="Optional [{date, close, ret}] index series")
    seed_demo: Optional[bool] = Field(False, description="Ignore 'news' and analyse a synthetic demo batch")


class AnalyzeResponse(BaseModel):
    n_articles: int = 0
    n_confident: int = 0
    n_abstained: int = 0
    overall_index: float = 0.0
    coverage: float = 0.0
    low_confidence: bool = False
    n_windows: int = 0
    shifts: List[Dict[str, Any]] = []
    correlation: Dict[str, Any] = {}
    status: str = ""
    classifier: str = ""
    disclaimer: str = ("Observational, historical sentiment analysis only. This is NOT investment advice, a "
                       "prediction, or a trading signal; a sentiment-return correlation is descriptive and does "
                       "not imply causation. Low-confidence articles are excluded and weak correlations are not reported.")


class HealthResponse(BaseModel):
    status: str
    classifier: str
    labels: List[str]
    version: str


__all__ = ["NewsItemIn", "AnalyzeRequest", "AnalyzeResponse", "HealthResponse"]
