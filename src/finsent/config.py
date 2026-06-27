"""Typed configuration + YAML loader for the finsent Financial-News-Sentiment system.

Single source of truth for the trainable sentiment classifier (FinBERT-family), the TF-IDF
baseline, the temporal aggregation + shift detection, the market-correlation analysis, the agent
decision thresholds (D1-D5), the datasets, and serving. Paths come from environment variables.

Pipeline: financial news (dated) -> classify sentiment (pos/neu/neg) -> aggregate into a sentiment
index over time -> detect shifts -> correlate with a stock-index return series (observational) ->
report. Only the sentiment classifier is trained; aggregation + correlation are algorithmic.

Internal label convention: 0 = negative, 1 = neutral, 2 = positive (matches FinBERT / Financial
PhraseBank). Per-article sentiment score: negative=-1, neutral=0, positive=+1.

Environment overrides
---------------------
* ``FINSENT_ARTIFACTS_DIR`` - base for data/models/runs (Drive on Colab)
* ``FINSENT_DATA_DIR``      - dataset cache / generated synthetic news + prices
* ``FINSENT_MODEL_DIR``     - trained models (the fine-tuned classifier)
* ``FINSENT_RUN_DIR``       - eval/benchmark/analysis JSON
* ``HF_HOME``               - HuggingFace cache
* ``FINSENT_LLM_API_KEY``   - optional key for the LLM agent brain
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Canonical 3-class label scheme (FinBERT / Financial PhraseBank).
LABELS: List[str] = ["negative", "neutral", "positive"]
LABEL2ID: Dict[str, int] = {l: i for i, l in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: l for i, l in enumerate(LABELS)}
SCORE: Dict[str, int] = {"negative": -1, "neutral": 0, "positive": 1}


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def artifacts_dir() -> Path:
    return Path(_env("FINSENT_ARTIFACTS_DIR", "artifacts")).expanduser()


def data_dir() -> Path:
    return Path(_env("FINSENT_DATA_DIR", str(artifacts_dir() / "data"))).expanduser()


def model_dir() -> Path:
    return Path(_env("FINSENT_MODEL_DIR", str(artifacts_dir() / "models"))).expanduser()


def run_dir() -> Path:
    return Path(_env("FINSENT_RUN_DIR", str(artifacts_dir() / "runs"))).expanduser()


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Sentiment training data + a synthetic dated-news + price generator (offline / tests).

    The trainable classifier uses a real labelled corpus (Financial PhraseBank) when available;
    offline, a SYNTHETIC generator (``data/synth_news.py``) emits templated financial headlines
    with an embedded gold sentiment + a correlated synthetic PRICE series, so the whole pipeline
    (classify -> aggregate -> correlate -> agent) runs with no torch/network.
    """
    # Real labelled sentiment corpus (VERIFY id/license in the brief; Financial PhraseBank is the canonical one).
    sentiment_dataset: str = "takala/financial_phrasebank"   # FLAG: CC-BY-NC-SA 3.0 (non-commercial)
    sentiment_config: str = "sentences_allagree"             # the high-agreement subset
    text_column: str = "sentence"
    label_column: str = "label"
    use_hf: bool = False                     # default to the synthetic generator offline
    # Synthetic spine knobs:
    n_news: int = 1200                       # generated dated headlines
    n_days: int = 180                        # trading-day span for the time series
    seed: int = 42
    val_size: float = 0.15
    test_size: float = 0.15


@dataclass
class ModelConfig:
    """Fine-tuning the financial-sentiment classifier (a FinBERT-family transformer)."""
    base_model: str = "ProsusAI/finbert"             # FinBERT (3-class, Apache upstream; ⚠️ no HF-card license); fine-tuned on the corpus
    backbone_fallback: str = "distilbert-base-uncased"
    # cleanest-license zero-shot reference (Apache-2.0 on its HF card) vs ProsusAI/finbert (no card license):
    zero_shot_reference: str = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
    num_labels: int = 3
    max_length: int = 128
    num_train_epochs: int = 4
    learning_rate: float = 2.0e-5
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    label_smoothing: float = 0.0
    class_weighted: bool = True              # neutral-heavy imbalance
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    seed: int = 42
    output_subdir: str = "classifier"
    baseline_filename: str = "tfidf_baseline.joblib"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir

    @property
    def baseline_path(self) -> Path:
        return self.output_dir / self.baseline_filename


@dataclass
class AggregateConfig:
    """Temporal aggregation of per-article sentiment into an index + shift detection."""
    window: str = "D"                        # "D" daily | "W" weekly
    min_articles_per_window: int = 3         # windows below this are low-coverage
    smooth_span: int = 3                     # rolling-mean span for the index
    shift_zscore: float = 1.5                # |z| of the window-to-window change flagged as a shift


@dataclass
class MarketConfig:
    """Market-correlation analysis (observational; NOT a trading signal)."""
    price_source: str = "synthetic"          # "synthetic" | "yfinance" | "csv"
    index_symbol: str = "^VNINDEX"           # the title's Vietnamese market; "^GSPC" for the S&P 500
    max_lag: int = 5                         # lead-lag window (days) for cross-correlation
    min_abs_corr: float = 0.2                # |r| below this -> "no meaningful correlation"
    significance_alpha: float = 0.05         # p-value threshold for reporting a correlation


@dataclass
class AgentConfig:
    """Sentiment agent decision thresholds (D1-D5) + optional LLM brain."""
    # D1 - ingest gate
    min_articles: int = 5
    min_chars: int = 10
    # D2/D3 - per-article classify + calibrated abstention
    abstain_min_conf: float = 0.45           # below this top-prob -> "uncertain", excluded from the index
    abstain_min_margin: float = 0.10         # top1-top2 margin floor
    # D4 - aggregation / shift gate
    min_index_coverage: float = 0.4          # fraction of windows with enough confident articles
    # D5 - market correlation / report gate
    require_significant_corr: bool = True     # only report a correlation if |r|>=min and p<alpha
    # optional cloud brain (off by default; the agent runs fully on rules)
    llm_fallback_enabled: bool = False
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key_env: str = "FINSENT_LLM_API_KEY"


@dataclass
class ServingConfig:
    model_version: str = "v1"
    api_title: str = "Financial News Sentiment API"
    api_version: str = "1.0.0"
    log_jobs: bool = True
    job_log_subdir: str = "job_logs"

    @property
    def job_log_path(self) -> Path:
        return run_dir() / self.job_log_subdir / "jobs.jsonl"


@dataclass
class AppConfig:
    project_title: str = "Financial News Sentiment & Market Correlation System"
    author: str = "Le Dinh Minh Quan"
    student_id: str = "23127460"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    aggregate: AggregateConfig = field(default_factory=AggregateConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {"data": DataConfig, "model": ModelConfig, "aggregate": AggregateConfig,
             "market": MarketConfig, "agent": AgentConfig, "serving": ServingConfig}


def _build(cls, raw: Optional[Dict[str, Any]]):
    raw = raw or {}
    known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_config(path: Optional[str | os.PathLike] = None) -> AppConfig:
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    top = {k: raw[k] for k in ("project_title", "author", "student_id") if k in raw}
    sections = {name: _build(cls, raw.get(name)) for name, cls in _SECTIONS.items()}
    return AppConfig(**top, **sections)


def save_config(cfg: AppConfig, path: str | os.PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_dirs() -> Dict[str, Path]:
    dirs = {"artifacts": artifacts_dir(), "data": data_dir(), "models": model_dir(), "runs": run_dir()}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


__all__ = ["LABELS", "LABEL2ID", "ID2LABEL", "SCORE", "DataConfig", "ModelConfig", "AggregateConfig",
           "MarketConfig", "AgentConfig", "ServingConfig", "AppConfig", "load_config", "save_config",
           "ensure_dirs", "artifacts_dir", "data_dir", "model_dir", "run_dir"]
