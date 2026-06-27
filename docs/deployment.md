# P21 — Deployment

**Financial News Sentiment Analysis + Market Correlation** · package `finsent` · folder `21_Financial_News_Sentiment`
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment (21st / custom project)

This document describes how the trained system is served: the FastAPI service, the Gradio dashboard, Docker / Hugging Face Space packaging, CPU-vs-GPU serving, runtime market-price retrieval, environment configuration, and a worked request/response example.

> ⚠️ **OBSERVATIONAL ONLY — NOT INVESTMENT ADVICE.** Every response this service emits carries a `disclaimer` field. P21 is a historical / descriptive analysis tool. It produces **no recommendation, forecast, trade signal, or auto-action**, and **correlation is not causation**. The disclaimer is non-removable and is reproduced verbatim in `/analyze` output and on the dashboard. See [Ethics framing](#disclaimer-the-load-bearing-field) below and §10 of the design brief.

---

## 1. What gets served

The deployable artifact is **one trained component plus deterministic post-processing**:

| Layer | What it is | Trained? | Default serving |
|---|---|---|---|
| **Sentiment classifier** | FinBERT-family fine-tune (`ProsusAI/finbert`, fixed head `0=neg/1=neu/2=pos`) **or** TF-IDF+linear **or** finance-lexicon scorer | classifier only | **lexicon / TF-IDF on CPU** (offline default); FinBERT on GPU when available |
| **Calibrated abstention** | drop articles with `conf < 0.45` or `margin < 0.10` from the index | no (deterministic) | CPU |
| **Temporal aggregation + shift detection** | per-article score → daily/weekly **sentiment index** (mean of {−1,0,+1}); z-score change-points | no (deterministic) | CPU |
| **Market correlation** | returns vs sentiment, Pearson r + p-value + lead-lag, **significance-gated** | no (deterministic) | CPU |
| **Agent FSM** | D1→D5 orchestration (`src/finsent/agent/`) | no (deterministic) | CPU |

**Canonical label order is load-bearing:** `0 = negative · 1 = neutral · 2 = positive`; per-article numeric score `negative = −1 · neutral = 0 · positive = +1`; sentiment index over a window = **mean** of the kept article scores. The API never exposes raw model indices — predictions are mapped to label **names** before serialization (different FinBERT checkpoints use different `id2label`, e.g. `ProsusAI/finbert` is positive-first; remapping by index would silently corrupt output).

The **offline synthetic spine is the default**: `use_hf=False`, `price_source="synthetic"`. The service runs end-to-end on CPU with **no torch and no network** using the lexicon classifier and the synthetic correlated price series. GPU + FinBERT + real prices are opt-in via environment variables (below).

---

## 2. FastAPI service (`src/finsent/api/`)

Launch:

```bash
uvicorn finsent.api.app:app --host 0.0.0.0 --port 8000
# or
python -m finsent.api
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness / readiness probe + which classifier backend and price source are active |
| `POST` | `/analyze` | The core endpoint: a batch of dated news (+ optional prices) → per-article sentiment + sentiment-index time series + shifts + significance-gated correlation + disclaimer |
| `GET` | `/lexicon` | Returns the in-repo finance lexicon (Loughran-McDonald-style terms with polarity) used by the lexicon baseline / offline classifier |
| `GET` | `/` | Redirects to the Gradio dashboard (when co-mounted) |
| `GET` | `/docs` | Auto-generated OpenAPI / Swagger UI |

#### `GET /healthz`

Cheap, dependency-free. Confirms the process is up and reports the active configuration so an operator can tell at a glance whether it is the offline (lexicon/CPU/synthetic) or full (FinBERT/GPU/real-price) deployment.

```json
{
  "status": "ok",
  "classifier_backend": "lexicon",
  "device": "cpu",
  "price_source": "synthetic",
  "model_id": null,
  "version": "0.1.0"
}
```

When the FinBERT backend is loaded the body shows e.g. `"classifier_backend": "finbert"`, `"device": "cuda:0"`, `"model_id": "ProsusAI/finbert"`.

#### `POST /analyze` — the core endpoint

Accepts a batch of **dated** news items and an **optional** aligned price series. Runs the full 5-decision agent FSM and returns per-article sentiment, the aggregated sentiment-index time series, detected shifts, the significance-gated market correlation, and the disclaimer.

**Request body**

| Field | Type | Required | Notes |
|---|---|---|---|
| `articles` | `list[{date, text, id?, lang?}]` | yes | `date` = ISO `YYYY-MM-DD`; `text` = headline/body; `lang` optional (`en` default; `vi` is a flagged extension) |
| `prices` | `list[{date, close}]` or `list[{date, return}]` | no | If omitted, the service uses the configured `price_source` (synthetic by default; `yfinance` if enabled). Closes are converted to log-returns server-side. |
| `window` | `"daily"` \| `"weekly"` | no | Aggregation granularity (default `daily`). |
| `options` | object | no | Per-request overrides, e.g. `{"abstain_min_conf": 0.45, "max_lag": 5}` (clamped to safe ranges). |

The agent gates (locked thresholds, overridable within bounds via `options` or env):

- **D1 ingest:** `min_articles=5`, `min_chars=10` → refuses with `"insufficient input"` if unmet.
- **D2/D3 classify + abstain:** `abstain_min_conf=0.45`, `abstain_min_margin=0.10` → low-confidence articles are marked `uncertain` and **excluded from the index**.
- **D4 aggregate + shift:** `min_index_coverage=0.40`, `min_articles_per_window=3`, `shift_zscore=1.5` → reports a low-coverage index / claims no shifts when coverage is thin.
- **D5 correlate + report:** `require_significant_corr=True`, `min_abs_corr=0.20`, `significance_alpha=0.05`, `max_lag=5` → **abstains** with `"no reliable correlation"` unless `|r| ≥ 0.20` **and** `p < 0.05`.

**Response body (top level)**

| Field | Meaning |
|---|---|
| `articles` | per-article: `{id, date, label, score, confidence, margin, abstained}` — `label ∈ {negative,neutral,positive}`, `score ∈ {−1,0,+1}` |
| `sentiment_index` | time series `[{window, n_articles, n_kept, index}]` — `index` = mean score of kept articles in the window |
| `shifts` | detected change-points `[{window, z, direction}]` (z-score ≥ `shift_zscore`); `[]` when D4 coverage gate fails |
| `correlation` | significance-gated result (see below) |
| `coverage` | `{windows_total, windows_covered, coverage_ratio}` for the D4 gate |
| `decisions` | the 5 agent decisions with their gate outcomes (auditability) |
| `llm_note` | optional one-sentence advisory gloss, only if the LLM brain is enabled; **never** advice and never changes labels/index/verdict |
| `disclaimer` | the **non-investment-advice** string — always present |

The `correlation` object, when significant:

```json
{
  "significant": true,
  "pearson_r": 0.44,
  "p_value": 0.0013,
  "n": 178,
  "best_lag": 2,
  "lead_lag": [{"lag": -5, "r": 0.02}, "...", {"lag": 5, "r": 0.07}],
  "interpretation": "Sentiment index leads returns by ~2 days (descriptive, not predictive)."
}
```

When the gate fails (weak `|r|`, `p ≥ 0.05`, or `n < ~30`):

```json
{
  "significant": false,
  "verdict": "no_correlation",
  "reason": "no meaningful correlation (|r|<0.20 or p>=0.05)",
  "pearson_r": 0.06,
  "p_value": 0.41,
  "n": 178
}
```

The `β = 0` synthetic **control** series exercises exactly this path: the agent must report `no_correlation` and must not hallucinate a signal. Verified offline: with the linked series the agent recovers the baked-in lead-lag (sentiment leads returns ~2 days, `r ≈ 0.44`) and the control correctly reports `no_correlation`; all 5 decisions fire.

> The p-value is computed with a NumPy **t-approximation** (no SciPy dependency), keeping the offline CPU image minimal.

#### `GET /lexicon`

Returns the compact, in-repo finance lexicon used by the lexicon baseline and the offline classifier. The **full Loughran-McDonald dictionary is NOT redistributed** (Notre Dame SRAF, attribution-restricted); P21 ships a compact LM-style lexicon instead. Response:

```json
{
  "source": "compact in-repo LM-style finance lexicon (NOT the full Notre Dame SRAF dictionary)",
  "attribution": "Loughran & McDonald (2011), inspired; full dictionary at sraf.nd.edu",
  "n_terms": 240,
  "terms": [
    {"term": "beats", "polarity": "positive"},
    {"term": "missed", "polarity": "negative"},
    {"term": "guidance cut", "polarity": "negative"},
    {"term": "headwinds", "polarity": "negative"}
  ]
}
```

---

## 3. Gradio dashboard (`app/`)

The final product is a **dashboard**. Launch:

```bash
python -m finsent.api.dashboard          # standalone on :7860
# or it is co-mounted under the FastAPI app at "/"
```

Panels:

1. **Sentiment timeline** — the daily/weekly **sentiment index** (mean score, range −1…+1) over time, with **shift markers** at detected change-points and an **abstention band** showing windows below the coverage gate.
2. **Pos / neg / neu ratios** — the per-class composition of each window (stacked area / bars), making the neutral-heavy imbalance (~59% neutral, like PhraseBank) visible.
3. **Sentiment-vs-market overlay** — the sentiment index plotted against the **stock-index return series** (returns, not price levels), with the **best lead-lag** annotated and the significance verdict shown. When D5 abstains, the overlay is drawn but labelled **"no reliable correlation"** rather than reporting a misleading number.

Inputs: paste/upload a batch of dated news (CSV/JSON), choose `daily`/`weekly`, optionally upload prices or use the configured source. The dashboard calls the same agent pipeline as `/analyze`, so verdicts are identical.

**The non-investment-advice disclaimer is pinned at the top of the dashboard** and repeated under the market overlay, alongside an explicit "correlation ≠ causation" note. There is no "buy/sell" widget, no recommendation, and no auto-action anywhere in the UI.

---

## 4. CPU vs GPU serving

P21 is designed to serve fully on **CPU** by default and to use a **GPU** only for the optional FinBERT backbone.

| Backend | Device | When | Notes |
|---|---|---|---|
| **Finance lexicon** | CPU | offline default; CI; HF Space free tier | no torch, no network; deterministic; powers the `β=0` control test |
| **TF-IDF + LinearSVC / LogReg** | CPU | offline classical baseline | scikit-learn; LogReg gives near-calibrated probabilities for ECE |
| **Fine-tuned FinBERT** (`ProsusAI/finbert`) | **GPU preferred**, CPU possible | full deployment | BERT-base ~110M, max 512 tokens; CPU works for small batches but is slow |

Device selection: the service auto-detects CUDA when the FinBERT backend is requested and falls back to CPU. `/healthz` reports the resolved `device`. For batch throughput on GPU, articles are mini-batched and padded to 512. **None of the deterministic stages (aggregation, shift detection, correlation, agent FSM) need a GPU** — they are NumPy/pure-Python and run on CPU regardless of backend.

**Recommendation:** ship the **CPU lexicon/TF-IDF image** as the default (small, dependency-light, fully offline, license-clean) and offer the **GPU FinBERT image** as an opt-in for accuracy. The free HF Space tier should run the CPU lexicon backend.

---

## 5. Market price at runtime (never committed)

Real index data is **pulled at runtime and never committed** — every real route is redistribution-restricted:

| `price_source` | Route | ⚠️ License posture |
|---|---|---|
| `synthetic` (**default**) | in-repo generator `data/synth_news.py`: `return_t = β·sentiment_{t−1} + ε` | none — generated; safe to commit, ships as the offline default |
| `yfinance` | `^GSPC` (S&P 500), `^VNINDEX` (flaky) | ⚠️ Yahoo data = personal/research only; **redistribution prohibited** — pull at runtime, never store CSVs |
| `stooq` | `^SPX`, `^VNI` via pandas-datareader | ⚠️ no redistribution right; no adj-close; ~5y depth |
| `vnstock` | VN-Index / VN30 (TCBS/SSI) | ⚠️ **non-commercial / personal-research only**; vendor says "not for trading decisions" — matches P21's framing |

Behavior: if a request supplies `prices`, those are used directly. Otherwise the configured `price_source` is consulted; if it is `synthetic`, no network call is made. If a real source is enabled and the fetch fails (rate limit, offline), the service **falls back to synthetic** and notes this in the response so the demo never crashes. **Only derived correlation outputs/plots are stored — never raw vendor price series.**

---

## 6. Configuration via environment variables

All deployment knobs are environment variables (12-factor), layered over the `config.py` dataclass defaults. Locked defaults reproduce the offline synthetic spine.

| Env var | Default | Meaning |
|---|---|---|
| `FINSENT_CLASSIFIER` | `lexicon` | `lexicon` \| `tfidf` \| `finbert` |
| `FINSENT_MODEL_ID` | `ProsusAI/finbert` | HF id when `FINSENT_CLASSIFIER=finbert` |
| `FINSENT_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `FINSENT_USE_HF` | `false` | load HF model/data vs. offline spine |
| `FINSENT_PRICE_SOURCE` | `synthetic` | `synthetic` \| `yfinance` \| `stooq` \| `vnstock` |
| `FINSENT_WINDOW` | `daily` | `daily` \| `weekly` |
| `FINSENT_ABSTAIN_MIN_CONF` | `0.45` | D3 confidence floor |
| `FINSENT_ABSTAIN_MIN_MARGIN` | `0.10` | D3 top1−top2 margin floor |
| `FINSENT_MIN_INDEX_COVERAGE` | `0.40` | D4 coverage gate |
| `FINSENT_SHIFT_ZSCORE` | `1.5` | D4 shift-detection threshold |
| `FINSENT_MIN_ABS_CORR` | `0.20` | D5 minimum `|r|` to report |
| `FINSENT_SIGNIFICANCE_ALPHA` | `0.05` | D5 p-value threshold |
| `FINSENT_MAX_LAG` | `5` | lead-lag search range `[−5,+5]` |
| `FINSENT_LLM_FALLBACK_ENABLED` | `false` | optional advisory LLM gloss (off by default) |
| `ANTHROPIC_API_KEY` | — | required only if the LLM brain is enabled (`claude-haiku-4-5`) |
| `FINSENT_PORT` | `8000` | API port |

The optional LLM brain is **OFF by default**; even when enabled it produces only a one-sentence advisory neutral gloss and **never** gives investment advice or changes the labels/index/verdict.

---

## 7. Docker

A CPU image (lexicon/TF-IDF, fully offline) is the default; a GPU image adds torch + FinBERT.

```dockerfile
# deploy/Dockerfile (CPU, offline default)
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV FINSENT_CLASSIFIER=lexicon \
    FINSENT_PRICE_SOURCE=synthetic \
    FINSENT_USE_HF=false \
    FINSENT_PORT=8000
EXPOSE 8000 7860
CMD ["uvicorn", "finsent.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t finsent:cpu -f deploy/Dockerfile .
docker run -p 8000:8000 -p 7860:7860 finsent:cpu

# GPU / FinBERT variant
docker run --gpus all \
  -e FINSENT_CLASSIFIER=finbert \
  -e FINSENT_MODEL_ID=ProsusAI/finbert \
  -e FINSENT_DEVICE=cuda \
  -e FINSENT_USE_HF=true \
  -p 8000:8000 finsent:gpu
```

The CPU image needs no GPU base, no torch, and no network at runtime (synthetic prices) — it is the reproducible CI/demo path.

---

## 8. Hugging Face Space

Deploy the **Gradio dashboard** as the Space entrypoint (`app.py` calling `finsent.api.dashboard`). Recommended Space configuration:

- **Hardware:** CPU basic (free tier) running the **lexicon** backend + **synthetic** prices — license-clean, no GPU, no network, no NC data shipped.
- **Secrets:** set `ANTHROPIC_API_KEY` only if demonstrating the (off-by-default) LLM gloss.
- **Env:** `FINSENT_CLASSIFIER=lexicon`, `FINSENT_PRICE_SOURCE=synthetic`, `FINSENT_USE_HF=false`.
- **Upgrade path:** a GPU Space can set `FINSENT_CLASSIFIER=finbert` / `FINSENT_DEVICE=cuda` to demo the fine-tuned model.

⚠️ **License note for the Space:** the canonical training set **Financial PhraseBank (`takala/financial_phrasebank`) is CC-BY-NC-SA-3.0 — NON-COMMERCIAL**. Do **not** bundle PhraseBank (or NC-by-inheritance derivatives) into the Space artifact; the deployed demo runs on the **synthetic spine + compact in-repo lexicon**, which carry no such restriction. Real market prices are **redistribution-restricted** and pulled at runtime only. Vietnamese is a **flagged extension** (no validated VN financial-sentiment model/dataset exists); the Space serves English by default.

---

## 9. Request / response example

**Request**

```http
POST /analyze HTTP/1.1
Content-Type: application/json

{
  "window": "daily",
  "articles": [
    {"id": "a1", "date": "2026-01-05", "text": "Tech giant beats estimates, raises full-year guidance"},
    {"id": "a2", "date": "2026-01-05", "text": "Bank warns of headwinds as loan growth slows"},
    {"id": "a3", "date": "2026-01-06", "text": "Exporter missed revenue targets; guidance cut sharply"},
    {"id": "a4", "date": "2026-01-06", "text": "Market trades flat ahead of central bank decision"},
    {"id": "a5", "date": "2026-01-07", "text": "Chipmaker surges on record orders and upbeat outlook"}
  ]
}
```

(No `prices` supplied → the configured `price_source` is used; with the default that is the synthetic correlated series.)

**Response (abridged)**

```json
{
  "articles": [
    {"id": "a1", "date": "2026-01-05", "label": "positive", "score": 1, "confidence": 0.91, "margin": 0.62, "abstained": false},
    {"id": "a2", "date": "2026-01-05", "label": "negative", "score": -1, "confidence": 0.74, "margin": 0.33, "abstained": false},
    {"id": "a3", "date": "2026-01-06", "label": "negative", "score": -1, "confidence": 0.88, "margin": 0.55, "abstained": false},
    {"id": "a4", "date": "2026-01-06", "label": "neutral",  "score": 0,  "confidence": 0.49, "margin": 0.08, "abstained": true},
    {"id": "a5", "date": "2026-01-07", "label": "positive", "score": 1, "confidence": 0.93, "margin": 0.70, "abstained": false}
  ],
  "sentiment_index": [
    {"window": "2026-01-05", "n_articles": 2, "n_kept": 2, "index": 0.0},
    {"window": "2026-01-06", "n_articles": 2, "n_kept": 1, "index": -1.0},
    {"window": "2026-01-07", "n_articles": 1, "n_kept": 1, "index": 1.0}
  ],
  "shifts": [],
  "coverage": {"windows_total": 3, "windows_covered": 1, "coverage_ratio": 0.33},
  "correlation": {
    "significant": false,
    "verdict": "no_correlation",
    "reason": "n too small for a reliable correlation (n<~30)",
    "n": 3
  },
  "decisions": [
    {"id": "D1", "name": "ingest", "passed": true},
    {"id": "D2_D3", "name": "classify+abstain", "passed": true, "abstained": 1},
    {"id": "D4", "name": "aggregate+shift", "passed": false, "note": "low-coverage index (coverage 0.33 < 0.40)"},
    {"id": "D5", "name": "market-correlate", "passed": false, "note": "abstained: insufficient aligned points"}
  ],
  "llm_note": null,
  "disclaimer": "OBSERVATIONAL ONLY — NOT INVESTMENT ADVICE. This output is a historical/descriptive analysis of news sentiment and (where shown) its statistical association with market returns. Correlation is not causation. It is not a recommendation, forecast, or trade signal. Do not use it to make financial decisions."
}
```

Note how the small toy batch makes the gates visible: article `a4` is **abstained** (`confidence 0.49 < 0.45`? — here margin `0.08 < 0.10` triggers it) and excluded from the `2026-01-06` index; D4 reports a **low-coverage index**; D5 **abstains** because there are too few aligned points. On a full 180-day synthetic run the same pipeline instead returns `significant: true`, `pearson_r ≈ 0.44`, `best_lag: 2`.

---

## Disclaimer — the load-bearing field

The `disclaimer` field is **mandatory in every `/analyze` response** and is **pinned on the dashboard**. It states plainly:

> **OBSERVATIONAL ONLY — NOT INVESTMENT ADVICE.** This output is a historical / descriptive analysis of news sentiment and, where shown, its statistical association with market returns. **Correlation is not causation.** It is not a recommendation, forecast, or trade signal, and the system takes no auto-action. Do not use it to make financial decisions.

This is the deployment-level expression of the project's ethics centerpiece: observational-only framing, calibrated abstention so low-confidence is never presented as certain, significance gating against spurious correlations, and honest licensing (NC training data and redistribution-restricted prices are never shipped). See `docs/` ethics section / design brief §10 for the full treatment.
