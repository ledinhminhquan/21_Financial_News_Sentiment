# P21 — Privacy & Robustness

**Project:** Financial News Sentiment Analysis + Market Correlation (`finsent`)
**Author:** Le Dinh Minh Quan (23127460) · NLP in Industry — Final Assignment
**Canonical label order (load-bearing):** `0 = negative · 1 = neutral · 2 = positive` · per-article score `negative = −1 · neutral = 0 · positive = +1` · sentiment index per window = mean score.

This document covers two operational concerns that are first-class in a finance-adjacent system: **(1) Privacy** — what data the pipeline sees, retains, and emits; and **(2) Robustness** — the specific ways the input distribution, the labels, and the market signal can go wrong, and exactly how P21's deterministic agent gates (D1–D5) absorb those failure modes. The recurring theme is the same as the ethics framing: **in finance, overconfidence is the dangerous failure**, so every design choice here biases toward *abstaining* over *overclaiming*.

---

## 1. Privacy

### 1.1 What data the system actually touches

| Data class | Sensitivity | Where it comes from | Default handling |
|---|---|---|---|
| Financial news headlines / article text | **Public** (published news) | Synthetic generator (offline default) or a user-supplied batch | Processed in-memory; not persisted by default |
| Dates attached to each article | Public, but join-relevant | Same batch | Used only to align to return windows; not retained |
| Stock-index **return** series | Public market history | Synthetic (offline default) or runtime pull (Yahoo/Stooq/FRED/vnstock) | **Pulled at runtime, never committed**; not retained |
| **User watchlists / queries / the chosen tickers** | **Sensitive** | The caller / dashboard user | **Not retained by default** (see §1.2) |
| Per-article sentiment + the aggregated index | Derived | Computed by the pipeline | Returned to the caller; only aggregates logged |
| LLM "brain" prompts | Sensitive (would leave the box) | Only if `llm_fallback_enabled=True` | **OFF by default** (see §1.3) |

The classifier inputs (news text) are public information by construction — financial news is published. The privacy-sensitive surface is **not the news, it is the analysis**: *which* tickers a user asks about, *when*, and *what verdict* they got. A watchlist of symbols, a query pattern, or a timestamped "is sentiment turning negative on X?" request is materially sensitive — it leaks investment interest and intent. P21 treats that request metadata as the asset to protect, not the news corpus.

### 1.2 No query retention by default

The default posture is **stateless request handling**:

- The FastAPI `POST /analyze` endpoint consumes a batch of dated news (plus optional prices), returns the per-article sentiment, the sentiment-index time series, detected shifts, the significance-gated correlation, and the disclaimer — **and keeps nothing**. No request body, no ticker list, no per-user history is written to disk by default.
- The Gradio dashboard renders the timeline, the pos/neg/neu ratios, and the sentiment-vs-market overlay from the in-memory response. Watchlists entered in the UI live for the session only.
- Operational logging is **aggregate-only**: counts, rates, latency, abstention rate, coverage fraction, and the correlation verdict category — **not** the raw articles, the specific tickers, or the user's query text. This is enough to monitor the system (drift, abstention spikes, coverage collapse — the P12-derived monitoring) without building a profile of who asked what about which stock.
- The synthetic spine is the offline default, so the *demonstration* and CI paths never see real user queries at all.

If a deployment genuinely needs request persistence (e.g., to reproduce a flagged result), that is an **explicit, opt-in** configuration, not the default — and even then the privacy-correct unit to store is the derived correlation output/plot, never the raw query plus identity.

### 1.3 The LLM brain is OFF by default

The optional cloud "brain" (`anthropic`, `claude-haiku-4-5`, `llm_fallback_enabled=False`) is the only component that would transmit any input off-box. It is **disabled by default** and only activates if a key is explicitly set. Its role is strictly advisory: a single neutral one-sentence gloss. It **never** sees more than it needs, **never** gives investment advice, and **never** changes the labels, the index, or the verdict — so even when enabled it cannot turn the system into a recommender. Keeping it off by default means the standard P21 run is fully local: no news text, no watchlist, and no query ever leaves the machine.

### 1.4 Data-licensing as a privacy/redistribution boundary

Privacy here also means **not redistributing data we have no right to redistribute** — a governance concern that sits next to user privacy:

- ⚠️ **Financial PhraseBank (`takala/financial_phrasebank`, `sentences_allagree`) is CC-BY-NC-SA-3.0 — NON-COMMERCIAL.** Usable for this coursework with citation; **not shippable commercially**, and any redistributed derivative inherits NC + ShareAlike. Flagged loudly in the repo.
- ⚠️ **Every real market-price route is redistribution-restricted** — Yahoo/yfinance (personal/research only), Stooq (no redistribution right), FRED S&P (S&P DJI pre-approval), vnstock (non-commercial / personal-research only, explicitly "not for trading decisions"). P21 **pulls these at runtime and never commits the CSVs**; only derived correlation outputs and plots are stored.
- ⚠️ The **synthetic price + synthetic news spine is the default** precisely so the offline path carries no redistribution risk.
- ⚠️ The **Vietnamese extension** rests on a single unvalidated, unlicensed community dataset and a self-fine-tuned PhoBERT (`vinai/phobert-base` MIT; `phobert-base-v2` AGPL-3.0 — copyleft, product-hostile, flagged) — English is the verified default.

The net rule: **store the derived signal, not the source data; pull restricted data at runtime, never persist it.**

---

## 2. Robustness

Robustness in P21 is the property that the system **degrades into honest abstention, not into a confident wrong answer**, across the realistic ways finance text and finance markets misbehave. The mitigations cluster around three gates — **D3 (calibrated abstention)**, **D4 (coverage + shift)**, and **D5 (significance gating)** — plus calibration, which we treat as a robustness property in its own right.

### 2.1 Calibration is a robustness property (overconfidence is the dangerous failure)

In finance a confidently-wrong sentiment call is worse than an "I don't know," because a downstream reader may act on it. So P21 measures and enforces calibration as a core robustness guarantee, not an afterthought:

- **ECE** (Expected Calibration Error) + a reliability diagram are reported alongside Accuracy and Macro-F1, with **temperature scaling** as the standard post-hoc fix.
- The classifier exposes a **calibrated top-probability** and a **top1−top2 margin**, which are exactly the signals **D3** gates on.
- The risk-coverage curve and accuracy-on-accepted quantify the trade: as we abstain more, accepted-article accuracy rises. This is the agentic value-add — the system can *choose not to count* an article it is not sure about.

A well-calibrated model whose low-confidence outputs are dropped before they ever reach the index is the single most important robustness lever in the project.

### 2.2 Failure modes and the gate that absorbs each

| Robustness threat | Why it bites in finance | Mitigation | Gate / mechanism |
|---|---|---|---|
| **Domain jargon + implicit sentiment** ("missed estimates", "guidance cut", "beats", "headwinds") | Surface words are neutral; the sentiment is implicit and domain-specific. A generic lexicon mislabels. | FinBERT-family core trained on finance text; finance lexicon (Loughran-McDonald style) baseline; the synthetic generator deliberately embeds **implicit** sentiment so the classifier is non-trivially tested. | Classifier (D2) + lexicon baseline |
| **Neutral-heavy class imbalance** (~59% neutral in PhraseBank) | Accuracy is gamed by always predicting neutral; the rare negatives are the most decision-relevant. | **Macro-F1 as the headline metric** (not accuracy), class-weighting in training, per-class P/R/F1, weighted-F1, and the full confusion matrix (neu↔pos / neu↔neg are the diagnostic story). A **majority-class (always-neutral)** baseline makes the imbalance floor explicit. | Metric design + training |
| **Annotator label subjectivity** | PhraseBank labels are an investor-perspective judgment; reasonable annotators disagree. | Report **which agreement config** is used (`sentences_allagree` = 100% agreement headline; also `75agree` for literature comparability). Scores on `allagree` (~0.97 acc) vs `50agree` (~0.85–0.88) are **explicitly not comparable** and are never mixed. | Dataset discipline + reporting |
| **Per-model `id2label` mismatch** | `ProsusAI/finbert` is positive-first, `yiyanghkust/finbert-tone` is neutral-first — a wrong remap silently corrupts every prediction. | **Map predictions by LABEL NAME, never by index**, into the canonical `{neg:0, neu:1, pos:2}`. Twitter dataset Bearish/Bullish ids (0/1 swapped) are remapped at load. | Model registry |
| **Low per-article confidence** | An uncertain article should not move the index as if it were certain. | Drop articles below `abstain_min_conf=0.45` or with margin `< 0.10` **from the index** (marked "uncertain", excluded from aggregation). | **D3 abstention** |
| **Spurious correlation on short windows** | With few aligned points and multiple lags tested, a meaningless `r` looks "significant" by chance. | **Significance gating**: report a correlation only if `|r| ≥ min_abs_corr (0.2)` **and** `p < alpha (0.05)` (and enough aligned points); cross-correlation over lags `[−5,+5]`; multiple-comparison / Bonferroni and small-sample fragility disclosed. **The synthetic β=0 control** asserts the agent reports `no_correlation` — a built-in false-positive test. | **D5 significance gate** |
| **Distribution shift over time** | Market regimes change; the sentiment→return relationship is non-stationary. | Correlate on **returns, not price levels** (stationarity); rolling-window correlation surfaces instability; the **z-score shift / regime detector** (`shift_zscore=1.5`) flags change-points; P12-derived drift monitoring runs operationally. | **D4 shift** + monitoring |
| **Market-data gaps / holidays / non-trading days** | News dates and trading dates don't line up; naive joins silently misalign sentiment with the wrong day. | **Date alignment** that maps each news item to the *next tradable* return and uses only **past** data for any rolling statistic (look-ahead-safe joins, P18-derived). The synthetic spine uses an explicit `n_days` trading calendar. | Aggregation join discipline |
| **Thin coverage on a given day/week** | A window with one or two articles produces a noisy, unreliable index point. | **Coverage gate**: require `min_articles_per_window=3` and `min_index_coverage=0.4`; otherwise report a **"low-coverage index"** and claim no shifts. | **D4 coverage gate** |
| **Insufficient / malformed input batch** | Too few or empty articles → any downstream number is meaningless. | Refuse the batch (`min_articles=5`, `min_chars=10`) → "insufficient input". | **D1 ingest gate** |
| **Reverse causality / confounders** | News may follow price; a macro event drives both sentiment and returns. | Lead-lag sign is interpreted (`k>0` ⇒ sentiment leads; `k<0` ⇒ returns lead); **correlation ≠ causation** stated prominently; results are **observational only, never a trade signal**. | Reporting + ethics framing |

### 2.3 How the gates compose (D1 → D5)

The agent is a deterministic FSM, and the gates are **layered filters**: each one removes a class of garbage before the next stage can amplify it.

1. **D1 (ingest)** — too little input never produces a number at all.
2. **D2/D3 (classify + calibrated abstention)** — uncertain articles are excluded from the index, so the time series is built only from confident signal. This is where calibration pays off directly.
3. **D4 (aggregate + coverage + shift)** — a thinly-covered window is reported as low-coverage rather than over-trusted; shifts are claimed only when the z-score clears `1.5`.
4. **D5 (significance gating)** — even a clean index is correlated against returns **only** when `|r| ≥ 0.2` and `p < 0.05`; otherwise the verdict is **"no meaningful correlation."**

The empirical evidence that this composition works: on the offline lexicon-classifier + synthetic-price path, accuracy and Macro-F1 are both ~0.93, the agent **recovers the baked-in lead-lag** (sentiment leads returns ~2 days, `r ≈ 0.44`), and **the β=0 control correctly reports `no_correlation` with no hallucinated signal** — all five decisions fire. The β=0 control is the load-bearing robustness test: it proves the pipeline does not invent a relationship where there is none.

### 2.4 Robustness the system does *not* claim

Honesty about limits is itself a robustness practice:

- It is **not** a forecaster — recovering a *historical* lead-lag is not predicting the future, and the system emits no forecast, recommendation, or trade signal.
- A detected correlation is **observational**, subject to regime breaks, reverse causality, and confounders; it is reported with `r`, `p`, `n`, and the best lag so the reader can judge fragility.
- Vietnamese is a **flagged extension** on unvalidated, unlicensed data — its robustness is not established and it is not the measured default.
- Real market data is restricted and pulled at runtime; the *guaranteed-reproducible* claims are made on the synthetic spine, where ground truth is known.

The consistent design rule across both privacy and robustness: **retain only the derived signal, and when the signal is weak, say so.**
