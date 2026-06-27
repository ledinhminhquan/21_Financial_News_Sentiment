"""Stock-index price series loader: synthetic (default) / yfinance / CSV.

Returns a list of ``{date, close, ret}`` aligned (by date) to the news windows. The SYNTHETIC
source comes from the same generator that drives the news, so the sentiment->return correlation is
real and recoverable offline. yfinance / CSV are optional online sources (license: market data is
provider-specific - for research/observation only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def load_prices(cfg: AppConfig, dataset=None) -> List[Dict[str, Any]]:
    src = cfg.market.price_source
    if src == "yfinance":
        rows = _from_yfinance(cfg)
        if rows:
            return rows
        logger.warning("yfinance unavailable/empty; falling back to the synthetic price series")
    elif src == "csv":
        rows = _from_csv(cfg)
        if rows:
            return rows
        logger.warning("price CSV unavailable; falling back to the synthetic price series")
    return _from_synthetic(cfg, dataset)


def _from_synthetic(cfg: AppConfig, dataset=None) -> List[Dict[str, Any]]:
    if dataset is None:
        from ..data.synth_news import make_dataset
        dataset = make_dataset(cfg)
    return dataset.prices


def _from_yfinance(cfg: AppConfig) -> Optional[List[Dict[str, Any]]]:
    try:
        import yfinance as yf
        df = yf.download(cfg.market.index_symbol, period="1y", progress=False)
        if df is None or df.empty:
            return None
        rows: List[Dict[str, Any]] = []
        prev = None
        for ts, row in df.iterrows():
            close = float(row["Close"])
            ret = 0.0 if prev is None else (close - prev) / prev
            rows.append({"date": ts.date().isoformat(), "close": round(close, 4), "ret": round(ret, 6)})
            prev = close
        return rows
    except Exception as exc:
        logger.info("yfinance load failed (%s)", exc)
        return None


def _from_csv(cfg: AppConfig) -> Optional[List[Dict[str, Any]]]:
    import csv
    from ..config import data_dir
    path = data_dir() / "prices.csv"
    if not path.exists():
        return None
    try:
        rows: List[Dict[str, Any]] = []
        prev = None
        with path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                close = float(r.get("close") or r.get("Close"))
                d = r.get("date") or r.get("Date")
                ret = 0.0 if prev is None else (close - prev) / prev
                rows.append({"date": d, "close": round(close, 4), "ret": round(ret, 6)})
                prev = close
        return rows or None
    except Exception as exc:
        logger.info("price CSV load failed (%s)", exc)
        return None


__all__ = ["load_prices"]
