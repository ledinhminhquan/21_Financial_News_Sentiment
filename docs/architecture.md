# P21 — System Architecture

**Project:** Financial News Sentiment Analysis + Market Correlation
**Package:** `finsent` · **Folder:** `21_Financial_News_Sentiment`
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (custom 21st project)

> **Canonical label order (load-bearing, defined once in `config.py`):** `0 = negative · 1 = neutral · 2 = positive`. Per-article numeric score: `negative = −1 · neutral = 0 · positive = +1`. The aggregated **sentiment index** over any window = the **mean per-article score** in that window. Every module in the system reads this order from `config.py` — nothing hard-codes a private label map.

> **Scope & ethics, up front.** This system is **observational / historical only**. It classifies financial-news sentiment, aggregates it into a time series, and **correlates** that series with a stock-index return series. It makes **no forecast, no recommendation, and no trade signal**. "Correlation is not causation" is a first-class architectural constraint, enforced by a significance gate, not just a disclaimer.

---

## 1. Overview

P21 is a three-stage pipeline wrapped in a deterministic agent and a thin service layer:

1. **Classify** — each dated news item → `{negative, neutral, positive}` + a calibrated confidence.
2. **Aggregate** — per-article scores → a daily/weekly **sentiment index** time series, with coverage gating and z-score **shift detection**.
3. **Correlate** — the sentiment index vs a stock-index **return** series → Pearson `r` + p-value + **lead-lag** cross-correlation, reported only when statistically significant (the **significance gate**).

Exactly **one component is trained**: the financial-sentiment **classifier** (a fine-tuned FinBERT-family model, with TF-IDF / lexicon / majority / random baselines). Aggregation, shift detection, and correlation are **deterministic algorithms**, not learned. This is the key design lever: because only the classifier is "real ML", the rest of the pipeline can be exercised end-to-end on a **synthetic spine** with no torch and no network, isolating the classifier as the only measured component.

The mandatory agentic component is a **5-decision deterministic FSM** (`agent/`) that drives the pipeline and abstains — on low-confidence articles, on low-coverage windows, and on weak/insignificant correlations — rather than overclaiming.

---

## 2. End-to-end data flow

```
                ┌──────────────────────── OFFLINE SYNTHETIC SPINE (no torch · no network) ─────────────────────────┐
                │  data/synth_news.py                                                                              │
                │    smooth latent daily "market mood"  ──┬──▶ per-day headline label distribution (neutral-heavy) │
                │      (seed=42, n_days≈180, n_news≈1200) │      headlines built from data/lexicon.py              │
                │                                         │      → GOLD label embedded & recoverable               │
                │                                         └──▶ correlated price:  return_t = β·sent_{t−lag} + ε_t   │
                │                                                (β=0 CONTROL series → no link, abstention test)    │
                └───────────────────────────────────┬──────────────────────────────────────────────────────────────┘
                                                     │
  dated news batch ──────────────────────────────▶  │   (or real news via data/dataset.py: PhraseBank etc.)
  [{date, text, ...}]                                ▼
                                          ┌─────────────────────────┐
                            D1 ingest ───▶│   models/sentiment.py   │  loader: chooses classifier vs baseline
                          (enough valid   │   models/classifier.py  │  FinBERT, id2label-by-NAME → canonical 0/1/2
                           dated items)   │   models/baseline.py    │  TF-IDF+linear · lexicon · majority · random
                                          └────────────┬────────────┘
                                                       │  per-article: label + score(∈{−1,0,+1}) + confidence + margin
                                  D2/D3 calibrated     ▼
                                  abstention ─────────────────  drop conf<0.45 OR margin<0.10 from the index
                                                       │
                                                       ▼
                                          ┌─────────────────────────┐
                            D4 aggregate  │ aggregate/timeseries.py │  daily/weekly index = mean score per window
                            + shift gate ─│ aggregate/shift_detect  │  coverage gate + z-score shift detection
                                          └────────────┬────────────┘
                                                       │  sentiment_index[t] , shifts[]
                                                       ▼
                                          ┌─────────────────────────┐
                            D5 correlate  │   market/prices.py      │  returns: synthetic | yfinance | csv
                            + report gate ─│  market/correlate.py   │  Pearson r + p (numpy) + lead-lag over ±max_lag
                                          └────────────┬────────────┘   GATE: report only if |r|≥min AND p<alpha
                                                       │
                                                       ▼
                          per-article sentiment + sentiment-index time series + shifts
                          + significance-gated correlation (or "no meaningful correlation")
                          + ALWAYS a disclaimer (observational, not advice)
                                                       │
                         ┌─────────────────────────────┼─────────────────────────────┐
                         ▼                              ▼                             ▼
                  api/ (FastAPI /analyze)      Gradio DASHBOARD             autoreport/ + analysis/
                  JSON contract                timeline · pos/neg/neu       plots, metrics, report.md
                                               · sentiment-vs-market overlay
```

The same flow runs in two modes that differ **only** at the edges (data source and price source):

- **Offline default** — `data/synth_news.py` supplies dated news + a correlated price series; the classifier may be a lexicon/TF-IDF stand-in; correlation is numpy-only. No torch, no network, deterministic (`seed=42`).
- **Real mode** — `data/dataset.py` loads Financial PhraseBank (or an MIT alternative); the classifier is the fine-tuned FinBERT; `market/prices.py` pulls a real index series at runtime. The pipeline graph is unchanged.

---

## 3. Module map (`src/finsent/`)

### `config.py` — the single source of truth
Holds the **canonical label order** (`0=neg, 1=neu, 2=pos`), the **per-article score map** (`neg=−1, neu=0, pos=+1`), and all dataclass configs:

- `DataConfig` — `seed=42`, `n_days≈180`, `n_news≈1200`, `sentiment_config="sentences_allagree"`, `use_hf=False`.
- `ModelConfig` — `base_model="ProsusAI/finbert"`, fallback `distilbert-base-uncased`.
- `AggregateConfig` — `min_index_coverage=0.4`, `min_articles_per_window=3`, `shift_zscore=1.5`.
- `MarketConfig` — `price_source="synthetic"`, `max_lag=5`, `min_abs_corr=0.2`, `significance_alpha=0.05`, `require_significant_corr=True`.
- `AgentConfig` — D1–D5 thresholds: `min_articles=5`, `min_chars=10`, `abstain_min_conf=0.45`, `abstain_min_margin=0.10`, plus the aggregate/market thresholds above; `llm_fallback_enabled=False`.

Because the label order is load-bearing and per-model `id2label` maps **disagree**, every consumer maps predictions to the canonical order **by label name** via `config.py`, never by raw index.

### `data/` — corpora + the synthetic spine
- **`synth_news.py`** — the offline spine and the most novel piece. A smooth **latent daily "market mood"** signal drives two coupled outputs:
  1. each day's **headline sentiment-label distribution** (neutral-heavy, mimicking PhraseBank's ~59% neutral). Headlines are assembled from `lexicon.py` so the **gold label is embedded in the text and recoverable** by a lexicon/TF-IDF classifier — making the offline classifier non-trivial but deterministic.
  2. a **correlated stock-index return series** with a baked-in lead-lag: `return_t = β · sentiment_index_{t−lag} + ε_t`, `ε ~ N(0, σ²)`. Thus the daily sentiment index **leads** the price by `lag` days — a genuine, recoverable correlation. A **`β = 0` control** series has no link, used to assert the agent abstains (no hallucinated signal).
- **`lexicon.py`** — a compact in-repo finance sentiment lexicon (Loughran-McDonald *style*; the full LM dictionary is **not on HF** — Notre Dame SRAF, free academic use, attribution required — so a small curated list ships instead). Includes **implicit** finance cues ("missed estimates", "guidance cut", "beats", "headwinds") so the lexicon baseline and synthetic headlines are non-trivial.
- **`samples.py`** — a handful of committed example batches for smoke tests, demos, and the API/dashboard defaults.
- **`dataset.py`** — loads/normalizes real corpora into the canonical schema (`{date, text, label∈{0,1,2}}`), remapping each source's labels by name to canonical order.
- **`download_dataset.py`** — fetches HF datasets at runtime (never committed) and writes a local cache.

> **License flags (LOUD).** The canonical labelled corpus `takala/financial_phrasebank` (config `sentences_allagree`) is **CC-BY-NC-SA-3.0 — NON-COMMERCIAL**: fine for coursework **with citation**, NOT shippable commercially, and derivatives inherit NC + ShareAlike. MIT-clean alternatives exist but need remapping: `zeroshot/twitter-financial-news-sentiment` (MIT, but Bearish/Bullish ids are **swapped** vs ours → remap), `TheFinAI/fiqa-sentiment-classification` (MIT, continuous score → binned), `Jean-Baptiste/financial_news_sentiment` (MIT, the only real news-article text). NC-by-inheritance derivatives (`FinanceInc/auditor_sentiment`, `nickmuchi/...`, FinGPT mirrors) are flagged. **No validated Vietnamese financial-sentiment dataset/model exists** → Vietnamese is a **flagged extension** (base `vinai/phobert-base` MIT; PhoBERT v2 is AGPL-3.0 → flag). This is exactly why the synthetic spine, not a redistributable corpus, is the default.

### `models/` — classifier + baselines + registry
- **`baseline.py`** — the classical comparison the proposal requires, all offline:
  - **TF-IDF + LinearSVC / LogisticRegression** (sklearn; LogReg gives near-calibrated probabilities for the ECE comparison). This doubles as the **offline core** when no transformer is available.
  - **Finance lexicon** baseline (uses `data/lexicon.py`).
  - **Majority** baseline (always predicts `neutral` — the imbalance floor).
  - **Random** baseline.
- **`classifier.py`** — the trainable core: a fine-tuned **FinBERT-family** model (default `ProsusAI/finbert`, BERT-base ~110M) with a **fixed head `0=neg/1=neu/2=pos`**. Critical gotcha handled here: per-model `id2label` differs — `ProsusAI/finbert` is **positive-first**, `yiyanghkust/finbert-tone` is **neutral-first** — so predictions are mapped to canonical order **by label name**, never by index. Wrong index remapping silently corrupts every prediction. Cleanest-license zero-shot reference: `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (Apache-2.0, already canonical order). Backbone fallback: `distilbert-base-uncased`.
- **`sentiment.py`** — the loader/facade: selects classifier vs baseline based on config and availability, returns a uniform `predict(texts) → [{label, score, confidence, margin}]` interface so downstream code is model-agnostic. `top1−top2` **margin** is computed here for the abstention gate.
- **`model_registry.py`** — maps friendly model keys → HF ids, native `id2label`, the canonical remap, and license notes (so the **positive-first / neutral-first** trap and NC flags live in one place).

> **License flag.** `ProsusAI/finbert` has **no license on its HF card** (⚠️) though the upstream GitHub is Apache-2.0 — cite the GitHub LICENSE in docs, not the silent HF card. Several finance models are **unlicensed** on the Hub and must not be depended on.

### `aggregate/` — temporal sentiment index + shift detection
- **`timeseries.py`** — aligns each article to its date, buckets into **daily** (and rolled-up **weekly**) windows, and computes the **sentiment index = mean per-article score** per window (range `[−1, +1]`). Enforces the **coverage gate**: a window counts only if it has `≥ min_articles_per_window` confident articles; the overall index is "low-coverage" if fewer than `min_index_coverage` of windows qualify. Also produces the pos/neg/neutral ratios for the dashboard. Look-ahead-safe: rolling stats use only past data, and each news day aligns to the *next* tradable return.
- **`shift_detect.py`** — flags **sentiment shifts / regime changes** via rolling-mean ± `k·σ` z-score with `shift_zscore=1.5` (CUSUM optional). Reuses the P12 drift-monitoring pattern. Shifts are reported descriptively (and used by the dashboard / event windows), never as a trading trigger.

### `market/` — prices + significance-gated correlation
- **`prices.py`** — returns a stock-index price/return series from one of three sources behind a single interface: **`synthetic`** (default; from `synth_news.py`), **`yfinance`** (real, pulled at runtime), or **`csv`** (a user-supplied or runtime-cached file). All real routes (Yahoo/yfinance, Stooq, FRED, vnstock for VN-Index) are **redistribution-restricted** → pulled at runtime, **never committed**. Computes **log-returns** `r_t = ln(P_t/P_{t−1})` (stationary), never raw price levels (spurious).
- **`correlate.py`** — the market lens, **numpy-only** (no scipy):
  - **Pearson r** between the sentiment index and returns, with a **p-value** via the numpy **t-approximation** (`t = r·√((n−2)/(1−r²))`), plus `n`.
  - **Lead-lag cross-correlation** over lags `k ∈ [−max_lag, +max_lag]` (`max_lag=5`): does sentiment *lead* returns? Reports the lag of peak `|r|` (`k>0` ⇒ sentiment leads; `k<0` ⇒ returns lead / reverse causality).
  - **Significance GATE** (the abstention hook): report a correlation **only if** `|r| ≥ min_abs_corr (0.2)` **and** `p < significance_alpha (0.05)` **and** `n` is adequate; otherwise emit **"no meaningful correlation"**. Multiple-lag comparison risk, regime breaks, small-sample fragility, and **correlation ≠ causation** are surfaced in the output.

> **License flag.** Real price data is redistribution-restricted across the board: Yahoo = personal/research only; FRED S&P = "copyrighted, pre-approval required"; **vnstock (VN-Index) = non-commercial / personal-research only** (⚠️). Hence synthetic is the committed default and only **derived** correlation outputs/plots are stored.

### `training/` — fine-tuning the one trained component
Trains the FinBERT classifier on Financial PhraseBank (`sentences_allagree` headline; also reports `75agree` for literature comparability) with a fixed canonical head, class weighting for the neutral-heavy imbalance, and **calibration** (temperature scaling) so confidences are usable by the abstention gate. Persists checkpoints + the temperature into the model registry.

### `agent/` — the deterministic 5-decision FSM (mandatory agentic component)
Orchestrates the pipeline as a finite-state machine with exactly five decision points:

| # | State / decision | Gates on | Locked threshold | On fail |
|---|---|---|---|---|
| **D1** | Ingest gate | batch size + text validity | `min_articles=5`, `min_chars=10` | refuse → "insufficient input" |
| **D2/D3** | Classify + **calibrated abstention** | per-article top-prob + `top1−top2` margin | `abstain_min_conf=0.45`, `abstain_min_margin=0.10` | mark "uncertain", **exclude from index** |
| **D4** | Aggregate + shift gate | window coverage + window-to-window z-score | `min_index_coverage=0.4`, `min_articles_per_window=3`, `shift_zscore=1.5` | "low-coverage index" / no shifts claimed |
| **D5** | Market-correlate + report gate | `|r|` + p-value (+ n) | `require_significant_corr=True`, `min_abs_corr=0.2`, `significance_alpha=0.05`, `max_lag=5` | **ABSTAIN: "no reliable correlation"** |

An optional cloud **LLM brain** (`anthropic`, `llm_fallback_enabled=False` by default) is **advisory only**: it may add a one-sentence neutral gloss but **never** changes labels, the index, the verdict, or gives investment advice. The agent's value-add over a plain classifier = **calibrated abstention + temporal aggregation + shift detection + the significance-gated, observational market-correlation lens**.

### `api/` — FastAPI service
`POST /analyze`: accepts a batch of dated news (`[{date, text}]`) plus optional prices, runs the agent, and returns per-article sentiment + the sentiment-index time series + detected shifts + the significance-gated correlation + an explicit **disclaimer**. Lazy-imports heavy deps so the service starts on CPU.

### `analysis/` and `autoreport/`
- **`analysis/`** — evaluation: Accuracy + **Macro-F1** (headline, for the imbalanced 3-class) + per-class P/R/F1 + weighted-F1 + confusion matrix + **ECE** (calibration); correlation r/p/best-lag; risk-coverage / accuracy-on-accepted for the abstention story.
- **`autoreport/`** — renders metrics + plots (sentiment timeline, pos/neg/neu ratios, sentiment-vs-market overlay, confusion, reliability diagram) into a Markdown report and the dashboard figures.

### `monitoring/` and `automation/`
- **`monitoring/`** — operational drift/coverage monitoring (reused from P12) wrapping the same shift-detection signal used inside the pipeline.
- **`automation/`** — the end-to-end driver (data → train/eval → correlate → report) for CI and one-command reproduction.

### `grading/`
Self-check harness asserting the locked acceptance criteria, including the synthetic known-answer tests below.

---

## 4. Offline / degradation design

The system is built so that **everything except the FinBERT fine-tune runs with no torch and no network**. Four mechanisms make this work:

1. **Synthetic spine (`data/synth_news.py`).** A single latent "market mood" generates both the labelled news (with **embedded, recoverable gold labels**) and the **correlated price series** `return_t = β·sent_{t−lag} + ε_t`. This makes the *entire* downstream pipeline — aggregate, shift-detect, correlate, agent, eval, tests — deterministic and **unit-testable against a known answer**: the agent must (a) **recover the baked-in lead-lag** (sentiment leads returns by ~`lag` days), (b) report the correct **sign** of the correlation, and (c) on the **`β=0` control**, **abstain** with "no meaningful correlation". Verified offline numbers: acc ~0.93 / macro-F1 ~0.93 (lexicon classifier on synthetic), recovered lead-lag ~2 days at `r ~ 0.44`, and the control correctly reports `no_correlation` — all 5 decisions fire.

2. **Lexicon / TF-IDF stand-ins (`models/`).** When the transformer is unavailable (no torch, no weights, no network), `sentiment.py` falls back to the **finance-lexicon** scorer or **TF-IDF + linear** model. Because the synthetic headlines embed their gold label via the lexicon, these stand-ins are accurate enough to drive a meaningful end-to-end run — so abstention and the no-model branch are always exercised in CI.

3. **Numpy-only correlation (`market/correlate.py`).** Pearson r, the p-value (t-approximation), and the lead-lag scan are pure numpy — **no scipy/statsmodels dependency** on the default path. This keeps the correlation module importable and testable in a minimal environment and removes a heavy install from the critical path.

4. **Lazy imports.** Heavy/optional dependencies — `torch`/`transformers`, `yfinance`, `anthropic`, plotting — are imported **inside** the functions that need them, not at module top level. So importing `finsent`, starting the API, or running the synthetic test suite never requires the heavy stack; the real model, real prices, and the LLM brain load only when explicitly requested.

The locked CI/test defaults are therefore `use_hf=False`, `price_source="synthetic"`, `llm_fallback_enabled=False` — a fully offline, deterministic, license-clean path — with real datasets, real prices, and the FinBERT core all available as opt-in upgrades that leave the pipeline graph unchanged.

---

## 5. Reuse map

- **P11 (Fake-News Detection)** — transformer-vs-TF-IDF classifier pattern, calibration/ECE + temperature scaling + abstention harness, and the repo/config/logging/registry/autoreport/cli/api templates. P21's classifier track is a direct sibling (finance 3-class instead of fake/real).
- **P12 (Drift Monitoring)** — drift/monitoring scaffolding reused for **sentiment-shift / regime detection** and the index-coverage gate (`aggregate/shift_detect.py`, `monitoring/`).
- **P18 (Temporal reasoning)** — time-series handling reused for the **dated-news → windowed sentiment index** alignment and look-ahead-safe joins.
- **P02 exemplar** — repo layout, config dataclasses, model registry, autoreport, grading, automation, and the **embedded-gold synthetic spine** pattern.

**New in P21:** the finance sentiment classifier + lexicon (with implicit sentiment and neutral-heavy imbalance); the dated-news + correlated-price synthetic generator (`r_t = β·sent_{t−lag} + ε`, with a β=0 control); the temporal sentiment-index aggregation + shift detection; and the **significance-gated market-correlation module** plus the sentiment agent — the observational lens that takes P21 beyond a plain classifier.
