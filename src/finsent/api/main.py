"""FastAPI service for the financial-news sentiment + market-correlation system.

Endpoints
---------
* ``GET  /healthz`` / ``GET /readyz`` / ``GET /version`` / ``GET /lexicon``
* ``POST /analyze`` - a batch of dated news (+ optional prices) -> per-article sentiment +
  sentiment-index time series + shifts + significance-gated market correlation + a disclaimer.

Observational only - every response carries the NOT-investment-advice disclaimer.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .. import __version__
from ..config import LABELS
from ..logging_utils import get_logger
from .dependencies import get_agent, get_config
from .schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse

logger = get_logger(__name__)
cfg = get_config()
app = FastAPI(title=cfg.serving.api_title, version=cfg.serving.api_version)


def _resp(out: dict) -> AnalyzeResponse:
    return AnalyzeResponse(n_articles=out["n_articles"], n_confident=out["n_confident"],
                           n_abstained=out["n_abstained"], overall_index=out["overall_index"],
                           coverage=out["coverage"], low_confidence=out["low_confidence"],
                           n_windows=out["n_windows"], shifts=out["shifts"], correlation=out["correlation"],
                           status=out["status"], classifier=out["classifier"])


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    agent = get_agent()
    return HealthResponse(status="ok", classifier=getattr(agent.model, "name", "?"),
                          labels=LABELS, version=__version__)


@app.get("/readyz")
def readyz() -> dict:
    get_agent()
    return {"status": "ready"}


@app.get("/version")
def version() -> dict:
    agent = get_agent()
    return {"app": __version__, "classifier": getattr(agent.model, "version", "?"),
            "model_version": cfg.serving.model_version}


@app.get("/lexicon")
def lexicon() -> dict:
    from ..data import lexicon as lx
    return {"positive": lx.POSITIVE[:30], "negative": lx.NEGATIVE[:30]}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    agent = get_agent()
    if req.seed_demo or not req.news:
        from ..data import samples
        news, prices = samples.seed_news(cfg)
    else:
        news = [{"id": n.id, "date": n.date, "text": n.text} for n in req.news]
        prices = req.prices or []
    if len(news) < cfg.agent.min_articles:
        raise HTTPException(status_code=422, detail=f"provide at least {cfg.agent.min_articles} dated articles")
    return _resp(agent.analyze(news, prices))


__all__ = ["app"]
