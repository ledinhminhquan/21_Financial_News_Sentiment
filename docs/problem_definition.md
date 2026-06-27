# P21 — Problem Definition

**Project:** Financial News Sentiment Analysis + Market Correlation
**Package:** `finsent` · **Folder:** `21_Financial_News_Sentiment`
**Author:** Le Dinh Minh Quan (student 23127460) · **Course:** NLP in Industry — Final Assignment (21st / custom project)

> **Canonical label order (load-bearing, matches `config.py`):** `0 = negative · 1 = neutral · 2 = positive`.
> **Per-article numeric score:** `negative = −1 · neutral = 0 · positive = +1`. The aggregated **sentiment index** over a time window = the **mean** of these scores.

---

## 1. What this project is

P21 takes a batch of **dated financial-news items** (English, with Vietnamese as a flagged extension) and does three things, in order:

1. **Classify** each news item's sentiment as **positive / negative / neutral**.
2. **Aggregate** the per-item sentiments into a **daily / weekly sentiment-index time series**, and detect **sentiment shifts** (regime changes) in that series.
3. **Correlate** the aggregated sentiment index with a **stock-index return series** (the title references the Vietnamese stock market / VN-Index) as an **observational, historical** analysis — Pearson correlation plus lead-lag cross-correlation, **gated on statistical significance**.

The final deliverable is a **dashboard** (sentiment timeline, positive/negative/neutral ratios, and a sentiment-vs-market overlay) backed by a FastAPI service and a deterministic agent.

This is **explicitly not investment prediction, advice, or a trading signal.** The market-correlation step is a descriptive lens on *what already happened*, never a forecast. That framing is the ethical centerpiece of the project and is repeated wherever the system produces output (see §6 and the ethics document).

---

## 2. Why financial-news sentiment is hard

Sentiment analysis on financial text is **not** the same problem as product-review or movie-review sentiment. General-purpose sentiment models trained on consumer reviews perform poorly here, for several domain-specific reasons:

- **Domain jargon and a specialised vocabulary.** Terms like *"missed estimates," "guidance cut," "headwinds," "beat consensus," "dovish," "writedown," "buyback," "downgrade,"* and *"impairment"* carry strong, specific sentiment that a general model has never learned. A word that is neutral in everyday English (*"liability," "exposure," "aggressive," "cheap"*) is loaded in a financial context.
- **Implicit and context-dependent sentiment.** The polarity is frequently *implied* rather than stated. *"Revenue grew, but margins compressed"* is mixed-to-negative without a single explicit negative word. *"In line with expectations"* is neutral; *"below expectations"* is negative; *"well above the high end of guidance"* is strongly positive — all phrased as plain statements of fact. P21's synthetic generator deliberately bakes in this **implicit finance sentiment** (e.g. "missed estimates," "guidance cut," "beats," "headwinds") so the lexicon/stub classifier is genuinely non-trivial, not a keyword lookup.
- **Perspective matters.** Financial sentiment is annotated from the **investor's perspective** — "is this good or bad for the share price / the firm's prospects?" — not from a generic positive/negative reading. The canonical corpus (Financial PhraseBank, Malo et al. 2014) is labelled exactly this way, which is why model and data must agree on that convention.
- **Heavy neutral imbalance.** Most financial news is factual and neutral. Financial PhraseBank is **~59% neutral**, so a model can score high *accuracy* by predicting "neutral" constantly while being useless on the rare, decision-relevant **negative** items. This is why P21 leads with **Macro-F1**, reports **per-class** precision/recall/F1, and uses a **majority-class (always-neutral) baseline** as the floor.
- **Annotator subjectivity.** Even expert annotators disagree on financial tone. PhraseBank ships agreement-level configs (`sentences_allagree` = 100% agreement, down to `sentences_50agree`); reported accuracy is **not comparable across configs** (≈0.97–0.98 on `allagree` vs ≈0.85–0.88 on `50agree`). P21 headlines on `sentences_allagree` and must state which config a number came from.
- **Overconfidence is dangerous.** A confidently-wrong sentiment call in finance is worse than an "I'm not sure." This motivates **calibration** (Expected Calibration Error) and **calibrated abstention** as first-class parts of the system, not afterthoughts.

---

## 3. The three parts, in detail

### Part A — Classify (the one trainable component)

The **only trained model** in P21 is the financial-sentiment classifier. The default trainable core is a **FinBERT-family** model — `ProsusAI/finbert` — fine-tuned to a **fixed head `{0:neg, 1:neu, 2:pos}`**.

> **Load-bearing gotcha:** every FinBERT variant ships a *different* native `id2label`. `ProsusAI/finbert` is **positive-first** (`{0:positive, 1:negative, 2:neutral}`); `yiyanghkust/finbert-tone` is **neutral-first** (`{0:Neutral, 1:Positive, 2:Negative}`). Predictions are therefore mapped **by label name, never by index** — a wrong index remap silently corrupts every output. The clean canonical reference is `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (already `{0:neg,1:neu,2:pos}`, Apache-2.0).

The proposal explicitly asks for a **classical comparison**, so the classifier is benchmarked against:

- **TF-IDF + LinearSVC / LogisticRegression** (scikit-learn) — also the fully-offline core,
- a **majority-class** baseline (always "neutral") — the imbalance floor,
- a **finance lexicon** baseline in the **Loughran-McDonald** style (the full LM dictionary is not on the Hugging Face Hub — it lives at Notre Dame SRAF — so a compact in-repo lexicon is used), and
- a **random** baseline.

Aggregation, shift detection, and correlation (Parts B and C) are **deterministic algorithms, not learned models** — which is precisely why the offline synthetic spine can isolate the classifier as the only measured component.

### Part B — Aggregate into a sentiment index over time

Each classified item is converted to a numeric score (`neg = −1, neu = 0, pos = +1`). Items are grouped by their date into **daily** (and **weekly**) windows, and the **sentiment index** for a window is the **mean** of its item scores. Low-confidence items are **dropped** from the index before averaging (calibrated abstention, §5), and a **coverage gate** prevents claiming an index value for sparse windows. **Sentiment shifts** (regime changes) are flagged with a **z-score** change-point rule (`shift_zscore = 1.5`). This temporal layer turns a stream of one-off classifications into a monitorable **media-tone signal**.

### Part C — Correlate with the market (the agreed enhancement)

The aggregated sentiment index is correlated against a **stock-index return series** — **returns, not raw price levels** (raw levels produce spurious correlations). The analysis is **observational**:

- **Pearson r** with a **p-value** (computed via a numpy t-approximation — no scipy dependency) and the aligned sample size *n*.
- **Lead-lag cross-correlation** over lags `k ∈ [−max_lag, +max_lag]` (`max_lag = 5`), reporting the lag of peak `|r|`: does sentiment **lead** returns, or do returns lead sentiment (reverse causality)?
- **Significance gating** — a correlation is reported **only if** `|r| ≥ min_abs_corr` and `p < alpha`; otherwise the system says **"no meaningful correlation."**

All real price routes (Yahoo / `yfinance`, Stooq, FRED, `vnstock` for the VN-Index) are **redistribution-restricted**, so they are pulled at runtime and **never committed**; the **synthetic correlated price series is the offline default** (§5).

---

## 4. Inputs and outputs

### Inputs

- A **batch of dated news items**: `{ date, text }` records (headlines or short articles), English by default.
- **Optionally**, a **stock-index price/return series** aligned to the same date range. If omitted, the offline synthetic price series is used.
- Configuration thresholds (abstention confidence/margin, coverage gate, correlation significance, max lag) — all defaulted in `config.py` / `AgentConfig`.

### Outputs

- **Per-article sentiment**: label (`negative` / `neutral` / `positive`) plus a **calibrated confidence**; low-confidence items are marked **uncertain** and excluded from the index.
- **Sentiment-index time series**: the daily/weekly mean-score series, with the positive/negative/neutral **ratio** per window.
- **Detected sentiment shifts** (with dates), or an explicit "no shifts claimed / low-coverage index" when the coverage gate fails.
- **Market-correlation result**: Pearson r, p-value, n, and the best lead-lag — **or** an explicit **"no reliable correlation"** when significance gating fails.
- A **disclaimer** on every report and the dashboard (observational only, correlation ≠ causation, not investment advice).
- A **dashboard**: sentiment timeline, pos/neg/neu ratios, and the sentiment-vs-market overlay.

The service surface is **FastAPI** (`POST /analyze`: a batch of dated news `[+ optional prices]` → per-article sentiment + the sentiment-index time series + shifts + the significance-gated correlation + disclaimer) plus a **Gradio dashboard**, packaged with Docker and a Hugging Face Space. It runs **offline on CPU** using the TF-IDF/lexicon classifier and synthetic prices.

---

## 5. The deterministic agent (the agentic component)

The mandatory agentic component is a **deterministic finite-state machine** with **five decision points** (under `src/finsent/agent/`):

1. **D1 — Ingest gate:** enough valid dated articles? (`min_articles = 5`, `min_chars = 10`) → else refuse the batch ("insufficient input").
2. **D2 — Classify:** per-article sentiment + confidence.
3. **D3 — Calibrated abstention:** drop articles below `abstain_min_conf = 0.45` or with top1−top2 `margin < 0.10` from the index (overconfidence in finance is dangerous) → mark "uncertain", exclude from the index.
4. **D4 — Aggregate + shift-detect:** build the daily/weekly index behind a **coverage gate** (`min_index_coverage = 0.4`, `min_articles_per_window = 3`) and flag shifts via **z-score** (`shift_zscore = 1.5`).
5. **D5 — Market-correlate + report:** Pearson + lead-lag with a **significance gate** — report a correlation **only if** `|r| ≥ min_abs_corr (0.2)` and `p < alpha (0.05)`, else "no meaningful correlation."

An optional LLM "brain" (`anthropic`) is **off by default**; when enabled it provides at most an **advisory, neutral, one-sentence gloss** and **never** gives investment advice or changes the labels, the index, or the verdict.

The **value-add over a plain classifier** = **calibrated abstention + temporal aggregation + shift detection + the significance-gated, observational market-correlation lens.**

### Offline synthetic spine (why the agent is testable)

The offline default is a **synthetic generator** (`data/synth_news.py`) driven by a smooth latent daily **"market mood"** that controls both:

1. each day's **headline sentiment-label distribution** (neutral-heavy, like PhraseBank), with headlines built from a finance lexicon so the **gold label is embedded and recoverable**; and
2. the **stock-index return series** with a baked-in lead-lag:
   **`return_t = β · sentiment_index_{t − lag} + ε_t`,  ε ~ N(0, σ²).**

So the daily sentiment index **genuinely leads** price by `lag` days — a **real, recoverable correlation** — while a **`β = 0` control** series has **no link**, used to prove the agent **abstains** instead of hallucinating a signal. This is the canonical CI/test path (`use_hf = False`, `price_source = "synthetic"`).

---

## 6. Scope and non-goals

**In scope:**

- English financial-news sentiment classification (3-class), with Vietnamese as a **flagged, lower-confidence extension**.
- Temporal aggregation into a sentiment index + shift detection.
- **Historical / observational** correlation of sentiment with market returns, significance-gated.
- A dashboard, an API, calibrated abstention, and a deterministic agent.

**Explicit non-goals:**

- **Not investment advice, prediction, or a trading signal.** The system makes no recommendation, forecast, or auto-action.
- **Not real-time.** The analysis is **batch / historical**; it explains past co-movement, it does not stream live signals.
- **Not a causal claim.** Lead-lag and any temporal-precedence result are **statistical observations**, never structural causation. Reverse causality (news follows price) and confounders (a macro event drives *both* sentiment and returns) are acknowledged.
- **Not a Vietnamese-financial product.** No validated Vietnamese financial-sentiment model or dataset exists (see §7); the VN path rests on a self-fine-tuned PhoBERT and an unvalidated community dataset — English is the verified default.
- **Not commercially shippable as-is.** The canonical dataset and several derivatives are **non-commercial** (see §7).

---

## 7. Data, models, and licensing flags

P21 is an **academic deliverable**, and several assets carry licenses that must be flagged loudly:

- ⚠️ **`takala/financial_phrasebank`** (config `sentences_allagree`, the canonical labelled corpus, labels `0:neg/1:neu/2:pos`) is **CC-BY-NC-SA-3.0 — NON-COMMERCIAL.** Usable for coursework with citation; **not** shippable commercially, and any redistributed derivative inherits NC + ShareAlike.
- ⚠️ **`ProsusAI/finbert`** has **no license on its Hugging Face card** (the Apache-2.0 license lives only in the upstream GitHub repo) — cite the GitHub LICENSE, do not rely on the silent HF card.
- ✅ **`mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`** is **Apache-2.0** and already canonical-ordered — the cleanest license-clean reference; backbone fallback is `distilbert-base-uncased`.
- ⚠️ **Cross-domain sets** have caveats: `zeroshot/twitter-financial-news-sentiment` (MIT, but its Bearish/Bullish ids are **swapped** vs ours — remap), `TheFinAI/fiqa-sentiment-classification` (continuous score → binned), `Jean-Baptiste/financial_news_sentiment` (MIT, the only real **news-article** text). Derivatives that embed PhraseBank (`FinanceInc/auditor_sentiment`, `nickmuchi/...`, FinGPT mirrors) inherit **NC by inheritance** and are flagged.
- ⚠️ **All real market-price routes** (Yahoo/`yfinance`, Stooq, FRED-S&P, `vnstock`) are **redistribution-restricted** → pulled at runtime, never committed; only derived correlation outputs/plots are stored. The **synthetic price series is the offline default.**
- ⚠️ **Vietnamese is a flagged extension.** No validated VN financial-sentiment model/dataset exists; base `vinai/phobert-base` is MIT, but `phobert-base-v2` is **AGPL-3.0** (copyleft / network clause — academic-OK, product-hostile).

---

## 8. Success criteria

P21 is considered successful when, on the offline synthetic spine (verified results in parentheses):

- **Classification quality** — **Accuracy** and **Macro-F1** are the headline metrics on the imbalanced 3-class task, with **per-class P/R/F1**, **weighted-F1**, a **confusion matrix**, and **ECE** (calibration). *Verified offline (lexicon classifier + synthetic data): accuracy ≈ 0.93, Macro-F1 ≈ 0.93.*
- **Calibration & abstention** — the system reports calibrated confidence and **abstains** on low-confidence articles (D3) rather than presenting uncertainty as certainty; calibration is measured by ECE.
- **Correlation recovery** — the agent **recovers the baked-in lead-lag**, finding that sentiment **leads** returns by ≈ 2 days at *r* ≈ 0.44.
- **Correct abstention on no-signal** — the **`β = 0` control** is correctly reported as **"no_correlation"** (no hallucinated signal).
- **All five decision points fire** correctly on the test fixtures.
- **Baseline ordering holds** — fine-tuned FinBERT ≥ zero-shot FinBERT ≥ TF-IDF+linear ≈ finance lexicon > majority (neutral) ≈ random.

---

## 9. Assignment mapping and how this extends the proposal

P21 is a **custom 21st project**, built on top of the twenty completed production systems. It maps to the assignment's required sections as follows:

- **Trainable core + classical baseline** → the FinBERT-family sentiment classifier benchmarked against the proposal-required **TF-IDF + linear** baseline, plus majority, finance-lexicon, and random baselines.
- **Metrics & calibration** → Accuracy / Macro-F1 / per-class / confusion / **ECE**.
- **Mandatory agentic component** → the **5-decision deterministic FSM** (ingest → classify → calibrated abstention → aggregate + shift-detect → market-correlate + report).
- **Deployment** → FastAPI `/analyze` + Gradio dashboard + Docker + Hugging Face Space, offline-capable on CPU.
- **Ethics & robustness** → observational-only framing, correlation ≠ causation, calibration/abstention, non-commercial dataset and restricted market-data licensing honesty, class-imbalance and label-agreement handling, and the spurious-correlation-on-short-windows risk addressed by significance gating.

**How it extends the original proposal.** The student's proposal asked to (a) **classify** the sentiment of financial news and (b) **aggregate** it into a daily/weekly **sentiment index** with **shift detection**, including the TF-IDF comparison. The **agreed enhancement** adds part (c): a **significance-gated, observational market-correlation lens** — Pearson + lead-lag between the sentiment index and a stock-index return series — framed strictly as **historical analysis, not prediction or advice**. This enhancement is what turns a sentiment classifier into a **media-tone-vs-market research instrument**, and it brings new, reusable machinery: the **temporal sentiment-index aggregation**, the **finance shift detection**, the **significance-gated correlation module + sentiment agent**, and the **synthetic correlated-price spine** (`return_t = β · sentiment_{t−lag} + ε`) with a baked-in, recoverable lead-lag plus a `β = 0` abstention control.

**Reuse map.** P21 reuses P11 (the fake-news classifier pattern + calibration/ECE + abstention), P12 (drift-monitoring → the sentiment-shift detection and operational monitoring), P18 (temporal reasoning for dated-news → windowed-index alignment), and the P02/P11 config/logging/registry/autoreport/monitoring/automation/grading/CLI/API templates plus the embedded-gold synthetic-spine pattern. **New in P21:** the finance sentiment classifier + lexicon, the dated-news + correlated-price synthetic generator, the temporal sentiment-index aggregation + shift detection, and the significance-gated market-correlation module + the sentiment agent.

---

## 10. Real-world use cases

P21's combination of classification, temporal aggregation, and observational correlation maps onto concrete, **non-advice** analytical use cases:

- **Media-tone monitoring** — track how the *tone* of coverage about a market, sector, or index evolves over days and weeks, and flag abrupt **tone shifts** for an analyst to investigate.
- **Research dashboards** — give analysts and researchers a sentiment timeline, pos/neg/neu ratio breakdowns, and a sentiment-vs-market overlay to *study* historical co-movement (and to see, with honest significance gating, when there is **no** reliable relationship).
- **Calibrated triage** — surface only confident classifications and abstain on the rest, so downstream readers never mistake a low-confidence call for a certain one.

In all cases the output is a **descriptive, observational lens** for human researchers — never an automated recommendation, forecast, or trade.
